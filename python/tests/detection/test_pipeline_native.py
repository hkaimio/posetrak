# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The pose loop reading every camera's frames through the native source, as a policy detection run does."""
import threading

from posetrak.analysis.native_source import NativeSource
from posetrak.detection.pipeline import CameraJob, DetectionLoop, DetectionPipeline
from tests.analysis.test_video_index import write_video
from tests.detection.test_pipeline_loop import CAMERAS, Boxes, CameraInfo, StepEstimator, new_run, session  # noqa: F401

FRAMES = 60


def test_cameras_read_through_native_sources_decode_side_by_side(session, tmp_path):
    sources, jobs = {}, []
    for cam in CAMERAS:
        path = write_video(tmp_path / f"{cam}.mp4", pts=range(FRAMES), size=(160, 96))
        source = NativeSource(path, f"v-{cam}")
        ordinals = list(range(2, FRAMES - 2))
        sources[str(path)] = (source, source.scan(), ordinals)
        jobs.append(CameraJob(CameraInfo(f"v-{cam}", cam, str(path), 30.0, 0, 0.0, label=cam),
                              ordinals[0], ordinals[-1] + 1, len(ordinals)))
    stop = threading.Event()
    watchdog = threading.Timer(20.0, stop.set)     # a loop waiting on a camera that cannot start ends only when stopped
    watchdog.start()
    try:
        frames = DetectionLoop(session, new_run(session), Boxes(), StepEstimator(), batch_frames=4, stop_event=stop,
                               reader=DetectionPipeline._native_reader(sources)).run(jobs)
    finally:
        watchdog.cancel()
    assert frames == len(CAMERAS) * (FRAMES - 4)
