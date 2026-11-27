# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Legacy image views reject policy timing before constructing an anchor clock."""
from types import SimpleNamespace

import pytest

from posetrak.db.db import create_session
from posetrak.db.time_maps import import_time_map
from posetrak.db.sync_repository import UnsupportedSyncFormat
from posetrak.sync.time_map import make_ledger


@pytest.fixture
def policy_view_session(tmp_path):
    conn = create_session(tmp_path / "views.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps) "
                 "VALUES ('video','capture','camera','missing.mp4',0,2,120)")
    ledger = make_ledger("source", [
        {"ordinal": i, "pts": i, "time_base": "1/120", "pts_segment": 0}
        for i in range(3)
    ], decoder="native-test")
    document = {
        "schema": "posetrak.time-map.v2",
        "required_capabilities": ["frame-ledger-v1", "support-intervals-v2", "spatial-reference-v1"],
        "policy": {"id": "qualified"},
        "videos": {"video": {
            "camera_id": "camera", "source_sha256": "source", "ledger": ledger,
            "models": [{"id": "clock", "pts_segment": 0, "rate": 1., "offset_s": 0.,
                        "source_kind": "manual", "reference": {
                            "id": "beacon", "kind": "beacon_effective", "location": [0., 0.]},
                        "uncertainty": {"covariance": None, "systematic_status": "unknown"}}],
            "intervals": [{"first_frame": 0, "end_frame": 3, "model_id": "clock",
                           "support_kind": "observed", "evidence": "manual_anchor"}],
        }},
    }
    config = import_time_map(conn, "capture", document, verify_sources=False)
    conn.execute("INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s) "
                 "VALUES ('sequence','capture',?,0,1)", (config,))
    queries = []
    conn.set_trace_callback(queries.append)
    yield conn, config, queries
    conn.close()


def test_pose_preview_rejects_policy_before_anchor_or_image_access(policy_view_session):
    from app.pose.main import PoseExtractionWindow

    conn, config, queries = policy_view_session
    view = SimpleNamespace(_session=conn, _shot_id="capture", _sync_config_id=config)
    with pytest.raises(UnsupportedSyncFormat, match="Pose preview OpenCV decoder requires a validated native"):
        PoseExtractionWindow._load_cameras_for_shot(view)
    assert not any("FROM SYNC_POINTS" in sql.upper() for sql in queries)


def test_object_crop_view_rejects_policy_before_anchor_or_image_access(qapp, policy_view_session):
    from app.ui.content_panels import ObjectCropGridWidget

    conn, _, queries = policy_view_session
    with pytest.raises(UnsupportedSyncFormat, match="Object sequence view OpenCV decoder requires a validated native"):
        ObjectCropGridWidget(conn, "sequence")
    assert not any("FROM SYNC_POINTS" in sql.upper() for sql in queries)



def test_assignment_queries_native_policy_without_legacy_anchors(policy_view_session):
    from posetrak.detection.assign_run import load_sync
    from posetrak.sync.values import SupportKind

    conn, config, queries = policy_view_session
    timing = load_sync(conn, config)
    estimate = timing.time_of_ordinal("video", 1)
    assert estimate.support_kind is SupportKind.OBSERVED
    assert estimate.time_s == pytest.approx(1 / 120)
    assert timing.ordinal_at_time("video", estimate.time_s).frame_address.ordinal == 1
    assert not timing.ordinal_at_time("video", 3 / 120).usable
    assert not timing.time_of_ordinal("video", 3).usable
    assert not any("FROM SYNC_POINTS" in sql.upper() for sql in queries)


def test_policy_finalisation_requires_verified_detection_source(policy_view_session):
    from app.pose.finalise import finalise_to_db
    from posetrak.sync.job import ProducerBindingError

    conn, config, _ = policy_view_session
    conn.execute(
        "INSERT INTO detection_runs(id,shot_id,sync_config_id,time_start_s,time_end_s,"
        "detector_model,pose_model,status,created_at) VALUES ('run','capture',?,0,1,"
        "'yolox','rtmpose-l-133kp','complete','test')", (config,)
    )
    before = tuple(conn.iterdump())
    with pytest.raises(ProducerBindingError, match="Missing native producer metadata"):
        finalise_to_db(conn, "run", "capture", config, [], "rtmpose-l-133kp")
    assert tuple(conn.iterdump()) == before



def _holdover_clock(policy_view_session):
    from posetrak.db.sync_repository import SyncConfigRepository
    from posetrak.sync.time_map import TimeMap

    conn, config, _ = policy_view_session
    document = SyncConfigRepository(conn).load_policy(config).clock().document
    video = document["videos"]["video"]
    video["ledger"] = make_ledger("source", [
        {"ordinal": i, "pts": i, "time_base": "1/120", "pts_segment": 0}
        for i in range(6)
    ], decoder="native-test")
    observed = video["intervals"][0]
    anchors = [1 / 120, 4 / 120]
    video["intervals"] = [
        {**observed, "first_frame": i, "end_frame": i + 1,
         "support_kind": "observed" if i in (1, 4) else "unqualified",
         "evidence": "manual_anchor" if i in (1, 4) else "conflicting" if i == 2 else "none",
         "anchor_pts_s": anchors,
         **({"reason": "outside_tested_envelope"} if i not in (1, 4) else {})}
        for i in range(6)
    ]
    return document, video, TimeMap(document)


def test_assignment_and_detection_keep_unqualified_candidate_times(policy_view_session):
    from posetrak.sync.policy_frames import PolicyFrames, camera_timing, detection_ordinals
    from posetrak.sync.values import SupportKind

    _, _, clock = _holdover_clock(policy_view_session)
    frames = PolicyFrames(SimpleNamespace(clock=lambda: clock))
    for i in (0, 2, 3, 5):
        result = frames.time_of_ordinal("video", i)
        assert result.support_kind is SupportKind.UNQUALIFIED
        assert result.uncertainty.systematic_status == "unknown"
        assert frames.frame_to_global_time(i, "video") == pytest.approx(i / 120)
        assert frames.ordinal_at_time("video", i / 120).frame_address.ordinal == i
    assert detection_ordinals(camera_timing(clock, "video"), "camera", 0, 6 / 120) == tuple(range(6))


def test_detection_preflights_untimed_ordinal_even_outside_requested_window(policy_view_session, monkeypatch):
    from posetrak.analysis import native_source
    from posetrak.detection.pipeline import DetectionPipeline
    from posetrak.sync.time_map import TimeMap

    conn, _, _ = policy_view_session
    document, video, _ = _holdover_clock(policy_view_session)
    video["intervals"] = video["intervals"][1:4]
    clock = TimeMap(document)

    def forbidden(*args, **kwargs):
        pytest.fail("Source scan must not begin before validating all camera timing")

    monkeypatch.setattr(native_source.NativeSource, "scan", forbidden)
    pipeline = SimpleNamespace(
        _session=conn, _native_job=SimpleNamespace(policy=SimpleNamespace(clock=lambda: clock)),
        _cameras=[SimpleNamespace(shot_video_id="video", label="camera-A", file_path="video.mp4")],
        _time_start_s=1 / 120, _time_end_s=3 / 120,
    )
    with pytest.raises(ValueError, match=r"Camera camera-A.*\[0, 1\), \[4, 6\)"):
        DetectionPipeline._prepare_native_sources(pipeline)
