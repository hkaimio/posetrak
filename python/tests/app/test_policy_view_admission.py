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
        "schema": "posetrak.time-map.v1",
        "required_capabilities": ["frame-ledger-v1", "support-intervals-v1", "spatial-reference-v1"],
        "policy": {"id": "qualified"},
        "videos": {"video": {
            "camera_id": "camera", "source_sha256": "source", "ledger": ledger,
            "models": [{"id": "clock", "pts_segment": 0, "rate": 1., "offset_s": 0.,
                        "source_kind": "manual", "reference": {
                            "id": "beacon", "kind": "beacon_effective", "location": [0., 0.]},
                        "uncertainty": {"covariance": None, "systematic_status": "unknown"}}],
            "intervals": [{"first_frame": 0, "end_frame": 3, "model_id": "clock",
                           "support": "observed-supported", "evidence": "manual_anchor"}],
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
