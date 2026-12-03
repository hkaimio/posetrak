# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Policy camera bindings are immutable during capture relabelling."""

import pytest

from posetrak.db.reassign_camera import (
    Assignment,
    CameraReassignError,
    PolicyCameraReassignError,
    reassign_cameras,
)
from posetrak.db.sync_repository import SyncConfigRepository
from .test_sync_job import labelled_session


def _config(conn):
    return conn.execute(
        "SELECT sync_config_id FROM pose_observation_sequences WHERE id='seq'"
    ).fetchone()[0]


@pytest.mark.parametrize("confirm_recompute", [False, True])
@pytest.mark.parametrize("pending_transaction", [False, True])
def test_policy_refusal_preserves_complete_session_and_transaction(
    labelled_session, confirm_recompute, pending_transaction
):
    conn = labelled_session
    config = _config(conn)
    policy = SyncConfigRepository(conn).load_policy(config)
    assert policy.clock().time_for_frame(policy.clock().address("video", 10)).usable
    # Selecting a manual configuration does not detach an existing policy binding.
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('manual','capture')")
    conn.execute("INSERT INTO sync_points VALUES ('manual','camera','video',0,1.0)")
    conn.execute(
        "UPDATE pose_observation_sequences SET sync_config_id='manual' WHERE id='seq'"
    )
    conn.commit()
    if pending_transaction:
        conn.execute("UPDATE sync_configs SET notes='pending' WHERE id='manual'")
    before = tuple(conn.iterdump())
    changes = conn.total_changes
    in_transaction = conn.in_transaction

    with pytest.raises(PolicyCameraReassignError) as caught:
        reassign_cameras(
            conn,
            "capture",
            [
                Assignment(
                    "video", "replacement-camera", camera_mode_id="replacement-mode"
                )
            ],
            confirm_recompute=confirm_recompute,
        )

    error = caught.value
    assert isinstance(error, CameraReassignError)
    assert error.capture_id == "capture"
    assert error.config_id == config
    assert error.code == "policy_camera_reassignment"
    assert "capture" in str(error) and config in str(error)
    assert tuple(conn.iterdump()) == before
    assert conn.total_changes == changes
    assert conn.in_transaction == in_transaction


@pytest.mark.parametrize("assignments", [[], [Assignment("video", "camera")]])
def test_policy_refuses_even_noop_reassignment(labelled_session, assignments):
    before = tuple(labelled_session.iterdump())
    with pytest.raises(PolicyCameraReassignError):
        reassign_cameras(labelled_session, "capture", assignments)
    assert tuple(labelled_session.iterdump()) == before


def test_policy_video_reference_refuses_even_if_header_capture_is_inconsistent(
    labelled_session,
):
    conn = labelled_session
    conn.execute(
        "INSERT INTO captures(id,session_id,capture_number) VALUES ('other','session',2)"
    )
    conn.execute("UPDATE sync_configs SET shot_id='other' WHERE id=?", (_config(conn),))
    conn.commit()
    before = tuple(conn.iterdump())
    with pytest.raises(PolicyCameraReassignError):
        reassign_cameras(conn, "capture", [Assignment("video", "camera")])
    assert tuple(conn.iterdump()) == before
