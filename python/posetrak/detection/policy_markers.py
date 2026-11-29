# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Native ArUco production for source-qualified policy marker jobs."""

from contextlib import closing
from dataclasses import dataclass

from posetrak.analysis.native_source import NativeSource
from posetrak.analysis.video_index import SessionIndexProvider
from posetrak.analysis.decoder_configuration import (
    DecoderConfiguration,
    require_decoder_configuration,
)
from posetrak.db.detection_producers import DetectionProducerRepository, MarkerJob
from app.pose.db_cache import (
    MarkerKeypointWriter,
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


@dataclass(frozen=True, slots=True)
class NativeMarkerResult:
    run_id: str
    cameras: tuple[str, ...]
    frames: int
    status: str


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
    for video in job.sources:
        source = NativeSource(video.path, video.video_id, cancelled=cancelled,
                              decoder_config=decoder_config,
                              index_provider=SessionIndexProvider(connection))
        index = source.scan(report=lambda text, camera=video.camera_id:
                            prepare and prepare(camera, text))
        repository.verify_index(job, index)
        sources.append((video, source, index))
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
            writer = MarkerKeypointWriter(
                connection, run, video.video_id, list(settings.marker_ids)
            )
            try:
                ordinals = range((-global_first.get(video.video_id,0)) % settings.frame_step, len(index.identities), settings.frame_step)
                with closing(source.selected(index, ordinals)) as frames:
                    for done, frame in enumerate(frames, 1):
                        if cancelled():
                            raise InterruptedError("Marker detection cancelled")
                        corners = detector.detect(
                            frame.image.bgr(),
                            video_id=video.camera_id,
                            frame_idx=frame.reference.ordinal,
                        )
                        writer.add_frame(frame.reference.ordinal, corners)
                        count += 1
                        if progress:
                            progress(done, len(ordinals), video.camera_id)
            finally:
                writer.finalise()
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
