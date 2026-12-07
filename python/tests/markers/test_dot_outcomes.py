# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The reader of the tracker's per-candidate dot outcomes."""
import json

from posetrak.db.db import create_session
from posetrak.markers import dot_outcomes
from tests.db.deletion_session import row


def outcome(conn, step, cand, kind, marker, cost, by="", tracklet=7):
    row(conn, "tracking_dot_outcomes", run_id="r", tracker_step=step, camera_idx=1, candidate_row=cand,
        tracklet_id=tracklet, video_frame=step, x=1.0, y=2.0, outcome=kind, person_id=0,
        marker_idx=marker, mahal_cost=cost, excluded_by=by)


def test_describe_summarises_a_tracklet(tmp_path):
    conn = create_session(tmp_path / "s.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    row(conn, "tracking_runs", id="r", active_camera_ids=json.dumps(["a", "b"]),
        marker_names=json.dumps(["hand", "forehead"]))
    row(conn, "tracking_runs", id="old")
    for step in range(6):
        outcome(conn, step, 0, "outside_gate", 1, 31.0)
    for step in range(6, 8):
        outcome(conn, step, 0, "excluded", 1, 4.0, by="segmentation_mask")
    outcome(conn, 8, 0, "assigned", 0, 2.0)
    outcome(conn, 9, 1, "no_slot", None, None, tracklet=8)
    conn.commit()

    assert dot_outcomes.describe(conn, "r", "b", 7) == (
        "outside gate 67 %, nearest forehead, cost 31.0; excluded 22 % by segmentation_mask, nearest forehead; "
        "assigned 11 %")
    assert dot_outcomes.describe(conn, "r", "b", 8) == "no slot 100 %"
    assert dot_outcomes.describe(conn, "r", "b", 99) == "the run never offered this tracklet to its dot assignment"
    assert dot_outcomes.describe(conn, "old", "b", 7) == "not recorded; run with --explain dots"
