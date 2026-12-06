# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""``evaluate_tracker.samples`` names a dot slot of the subject's placement set, never another marker."""
import json

import numpy as np
import pytest

from posetrak.db.db import create_session
from posetrak.markers import evaluate_tracker as ev
from tests.db.deletion_session import row


class Sync:
    def frame_to_global_time(self, frame, svid):
        return 0.0


@pytest.fixture
def run(tmp_path, monkeypatch):
    conn = create_session(tmp_path / "s.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    row(conn, "camera_instances", id="cam-id", label="cam")
    # the skeleton's markers: a body marker "nose" and the dot slot "dot"; both sit at (100, 100)
    row(conn, "tracking_runs", id="run", skeleton_id="skel", active_camera_ids=json.dumps(["cam"]),
        marker_names=json.dumps(["nose", "dot"]))
    row(conn, "tracking_run_persons", run_id="run", person_id=0, skeleton_id="skel", placement_set_id="set")
    row(conn, "marker_placements", set_id="set", marker_name="dot", row_idx=0, parent_joint="j",
        offset_x=0.0, offset_y=0.0, offset_z=0.0, source="manual")
    row(conn, "tracking_results", run_id="run", person_id=0, tracker_step=0, timestamp_s=0.0, is_smoothed=0)
    blob = np.zeros((1, 2, 8), np.float32)
    blob[0, :, 0:2], blob[0, :, 5] = 100.0, 1.0
    blob[0, 1, 0] = 100.5                       # "nose" is the nearer one
    blob[0, 0, 0] = 100.0
    row(conn, "tracking_obs_results", run_id="run", person_id=0, tracker_step=0, obs_blob=blob.tobytes())
    conn.commit()
    monkeypatch.setattr(ev, "load_camera_states", lambda c, shot: {"cam-id": None})
    monkeypatch.setattr(ev, "load_run_timing", lambda c, det: (Sync(), {"cam-id": "v"}))
    monkeypatch.setattr(ev, "collect_tracklets", lambda c, det, svid, lo, hi: {7: {0: (100.0, 100.0)}})
    monkeypatch.setattr("app.setup.extrinsics_solver._undistort_pts", lambda pts, state: np.asarray(pts, float))
    return conn


def test_dot_slots_come_from_the_placement_set(run):
    assert ev._dot_slots(run, "run", 0) == {"dot"}


def test_only_a_dot_slot_takes_a_dot(run):
    got = list(ev.samples(run, "shot", "det", [("cam-id", 7, 0, 0, "dot")], "run"))
    assert got == [(0, "dot")]            # the nearer body marker "nose" is not a candidate
