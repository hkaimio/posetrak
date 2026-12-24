# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Thread budgets preserve presentation identity and canonical marker bytes."""

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import FrozenInstanceError
from threading import Event, Thread

import cv2
import pytest
from app.pose.finalise import finalise_object_to_db
from posetrak.analysis.decoder_configuration import (
    DecoderConfiguration,
    DecoderConfigurationError,
    opencv_thread_budget,
)
from posetrak.analysis.native_source import NativeSource, NativeSourceError
from posetrak.analysis.native_video import VideoFrames
from posetrak.db.detection_producers import (
    DetectionProducerRepository,
    prepare_marker_job,
)
from posetrak.detection.marker_pipeline import MarkerDetectionPipeline
from posetrak.sync.job import ProducerBindingError

from .native_marker_fixture import render_video, seed_session


def serial():
    return DecoderConfiguration("SLICE", 1, 1, 1)


def threaded():
    return DecoderConfiguration.for_machine(resource_cap=4)


@pytest.mark.parametrize(
    "cpus,cap,decode,opencv,budget",
    [
        (24, None, 12, 12, 24),
        (64, None, 12, 12, 24),
        (4, None, 2, 2, 4),
        (8, None, 4, 4, 8),
        (24, 4, 2, 2, 4),
        (4, 24, 2, 2, 4),
        (2, None, 1, 1, 2),
        (1, None, 1, 1, 1),
        (None, None, 1, 1, 1),
    ],
)
def test_machine_default_has_one_shared_bounded_budget(
    monkeypatch, cpus, cap, decode, opencv, budget
):
    monkeypatch.setattr(
        "posetrak.analysis.decoder_configuration.os.process_cpu_count", lambda: cpus
    )
    config = DecoderConfiguration.for_machine(resource_cap=cap)
    assert config.audit() == {
        "threading_mode": "AUTO",
        "thread_count": decode,
        "opencv_threads": opencv,
        "resource_cap": budget,
    }
    with pytest.raises(FrozenInstanceError):
        config.thread_count = 99


@pytest.mark.parametrize(
    "mode,decode,opencv,cap",
    [
        ("bad", 1, 1, 4),
        ([], 1, 1, 4),
        ("AUTO", 0, 1, 4),
        ("AUTO", True, 1, 4),
        ("AUTO", 1.5, 1, 4),
        ("AUTO", 1, 0, 4),
        ("AUTO", 1, True, 4),
        ("AUTO", 1, 1, 0),
        ("AUTO", 1, 1, True),
        ("AUTO", 3, 2, 4),
    ],
)
def test_invalid_configuration_is_typed(mode, decode, opencv, cap):
    with pytest.raises(DecoderConfigurationError) as caught:
        DecoderConfiguration(mode, decode, opencv, cap)
    assert caught.value.code == "invalid_decoder_configuration"


@pytest.mark.parametrize("thread_mode", ["AUTO", "FRAME"])
@pytest.mark.parametrize(
    "camera,ambiguous", [(0, False), (1, False), (2, False), (0, True)]
)
def test_threaded_images_and_ledgers_match_origin_vfr_and_real_duplicate_pts(
    tmp_path, camera, ambiguous, thread_mode
):
    video = render_video(tmp_path / "video.mkv", camera, ambiguous=ambiguous)
    before = cv2.getNumThreads()
    a = NativeSource(video.path, "video", decoder_config=serial())
    b = NativeSource(
        video.path, "video", decoder_config=DecoderConfiguration(thread_mode, 2, 2, 4)
    )
    index = a.scan()
    other = b.scan()
    assert index == other
    assert index.ledger.id == other.ledger.id
    pixels = []
    for source, admitted in ((a, other), (b, index)):
        rows = []
        with closing(source.selected(admitted, range(len(index.identities)))) as frames:
            for frame in frames:
                assert cv2.getNumThreads() == source.decoder_config.opencv_threads
                rows.append(hashlib.sha256(frame.image.bgr()).hexdigest())
        pixels.append(rows)
    assert pixels[0] == pixels[1] == list(video.hashes)
    assert cv2.getNumThreads() == before
    if ambiguous:
        assert other.identities[4].pts == other.identities[5].pts
        with pytest.raises(NativeSourceError, match="does not identify one"):
            other.ordinal_for_pts(other.identities[4].pts, "1/1000")
    replacement = render_video(tmp_path / "replacement.mkv", (camera + 1) % 3)
    with pytest.raises(NativeSourceError) as caught:
        list(
            NativeSource(replacement.path, "video", decoder_config=threaded()).selected(
                index, [0]
            )
        )
    assert caught.value.code == "source_mismatch"


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("configured-marker-videos")
    return tuple(render_video(root / f"camera-{n}.mkv", n) for n in range(3))


def pipeline(conn, f, config, **kwargs):
    return MarkerDetectionPipeline(
        conn,
        "capture",
        f.config_id,
        0,
        2.39,
        marker_ids=["10", "11", "12"],
        dictionary="DICT_4X4_1000",
        capture_object_id=f.object_id,
        marker_body_definition_id="body",
        decoder_config=config,
        **kwargs,
    )


def test_run_audit_is_separate_from_cross_configuration_binding_and_corner_bytes(
    tmp_path, media
):
    f = seed_session(tmp_path, media)
    before = cv2.getNumThreads()
    with sqlite3.connect(f.path) as conn:
        conn.row_factory = sqlite3.Row
        snapshots = []
        for config in (serial(), threaded()):
            result = pipeline(conn, f, config).run()
            assert result.status == "complete"
            audit = json.loads(
                conn.execute(
                    "SELECT config_json FROM detection_runs WHERE id=?",
                    (result.detection_run_id,),
                ).fetchone()[0]
            )
            assert audit["native_decoder"] == config.audit()
            job = prepare_marker_job(conn, "capture", f.config_id)
            repository = DetectionProducerRepository(conn)
            original = repository.load(result.detection_run_id, job.policy)
            for video in job.sources:
                alternate = NativeSource(
                    video.path,
                    video.video_id,
                    decoder_config=(threaded() if config == serial() else serial()),
                ).scan()
                assert (
                    repository.register(result.detection_run_id, job, alternate)
                    in original
                )
            sequence = finalise_object_to_db(conn, result.detection_run_id)
            detections = [
                tuple(r)
                for r in conn.execute(
                    "SELECT shot_video_id,video_frame,keypoints FROM detection_keypoints WHERE detection_run_id=? ORDER BY shot_video_id,video_frame",
                    (result.detection_run_id,),
                )
            ]
            observations = [
                tuple(r)
                for r in conn.execute(
                    "SELECT camera_instance_id,video_frame,timestamp_s,kp_blob FROM pose_observations WHERE sequence_id=? ORDER BY camera_instance_id,video_frame",
                    (sequence,),
                )
            ]
            snapshots.append(
                (
                    detections,
                    observations,
                    [
                        (
                            p.video_id,
                            p.ledger_id,
                            p.producer_version,
                            p.source_index_digest,
                        )
                        for p in original
                    ],
                )
            )
        assert snapshots[0] == snapshots[1]
    assert cv2.getNumThreads() == before


def test_untyped_configuration_refuses_before_source_or_run(tmp_path, media):
    f = seed_session(tmp_path, media)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory = sqlite3.Row
        with pytest.raises(DecoderConfigurationError):
            pipeline(conn, f, {"thread_count": 12})
        assert conn.execute("SELECT count(*) FROM detection_runs").fetchone()[0] == 0
    with pytest.raises(DecoderConfigurationError):
        NativeSource("does-not-exist", "video", decoder_config={})


def test_threaded_cancellation_closes_input_and_restores_opencv(tmp_path):
    video = render_video(tmp_path / "cancel.mkv")
    before = cv2.getNumThreads()
    stop = Event()
    source = VideoFrames(
        video.path, "video", decoder_config=threaded(), cancelled=stop.is_set
    )
    with closing(iter(source)) as frames:
        next(frames)
        stop.set()
        with pytest.raises(InterruptedError):
            next(frames)
    assert not source.complete
    assert cv2.getNumThreads() == before
    renamed = video.path.with_suffix(".released")
    video.path.rename(renamed)
    renamed.rename(video.path)
    native = NativeSource(video.path, "video", decoder_config=threaded())
    index = native.scan()
    with closing(native.selected(index, [0, 4, 8])) as frames:
        next(frames)
    assert cv2.getNumThreads() == before
    assert len(list(native.selected(index, [8]))) == 1


def test_cancel_during_threaded_index_publishes_no_run_and_releases_decoder(
    tmp_path, media, monkeypatch
):
    f = seed_session(tmp_path, media)
    before = cv2.getNumThreads()
    stop = Event()
    original = VideoFrames.__iter__
    closed = []

    def cancel_mid_index(source):
        try:
            with closing(original(source)) as frames:
                for frame in frames:
                    yield frame
                    if frame.reference.ordinal == 2:
                        stop.set()
        finally:
            closed.append(True)

    def no_packet_list(*args, **kwargs):
        raise NativeSourceError("decode it", "frame_mismatch")

    monkeypatch.setattr("posetrak.analysis.native_source.packet_index", no_packet_list)
    monkeypatch.setattr(VideoFrames, "__iter__", cancel_mid_index)
    with sqlite3.connect(f.path) as conn:
        conn.row_factory = sqlite3.Row
        with pytest.raises(InterruptedError):
            pipeline(conn, f, threaded(), stop_event=stop).run()
        assert conn.execute("SELECT count(*) FROM detection_runs").fetchone()[0] == 0
    assert closed and cv2.getNumThreads() == before


def test_cancel_during_threaded_detection_never_finalizes_partial_run(tmp_path, media):
    f = seed_session(tmp_path, media)
    stop = Event()
    before = cv2.getNumThreads()
    with sqlite3.connect(f.path) as conn:
        conn.row_factory = sqlite3.Row
        result = pipeline(conn, f, threaded(), stop_event=stop).run(
            on_progress=lambda *args: stop.set()
        )
        assert result.status == "failed"
        with pytest.raises(ProducerBindingError, match="completed"):
            finalise_object_to_db(conn, result.detection_run_id)
        assert (
            conn.execute("SELECT count(*) FROM pose_observation_sequences").fetchone()[
                0
            ]
            == 0
        )
    assert cv2.getNumThreads() == before


def test_unconfigured_low_level_reader_keeps_legacy_pool_policy(tmp_path):
    video = render_video(tmp_path / "legacy-reader.mkv")
    previous = cv2.getNumThreads()
    frames = VideoFrames(video.path, "video")
    assert frames.decoder_config is None
    with closing(iter(frames)) as stream:
        next(stream)
        assert cv2.getNumThreads() == previous
    assert cv2.getNumThreads() == previous


def test_only_the_main_thread_changes_the_opencv_pool(monkeypatch):
    changes = []
    monkeypatch.setattr(cv2, "setNumThreads", changes.append)

    def use():
        with opencv_thread_budget(threaded()):
            pass

    worker = Thread(target=use)
    worker.start()
    worker.join()
    assert changes == []
    use()
    assert changes == [threaded().opencv_threads, cv2.getNumThreads()]
