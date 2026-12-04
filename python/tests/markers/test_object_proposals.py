# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Dot proposals and likely slots for a rigid object, which has no segmentation mask."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("PySide6")

from app.setup.extrinsics_solver import CamCalibState  # noqa: E402
from app.ui.dot_review import likely_slots, rigid_positions  # noqa: E402
from posetrak.markers import proposals  # noqa: E402
from posetrak.markers.autolabel import SlotPlacement  # noqa: E402

MARKERS = [{"name": n, "parent_joint": "prop_root", "offset": [x, 0.0, 0.0]}
           for n, x in (("dot0", 0.0), ("dot1", 0.5), ("dot2", 0.1))]


def test_slots_of_a_rigid_object_are_ranked_by_their_distance_on_it():
    assert likely_slots("dot0", "dot0", [], rigid_positions(MARKERS)) == ["dot2", "dot1"]


def test_markers_on_several_joints_give_no_positions():
    assert rigid_positions(MARKERS + [{"name": "wrist", "parent_joint": "hand", "offset": [0, 0, 0]}]) == {}


def test_without_a_mask_only_tracklets_near_a_slot_are_listed(monkeypatch):
    # camera at the origin looking along +z; the slot projects to the image centre
    K = np.array([[1000.0, 0, 960.0], [0, 1000.0, 540.0], [0, 0, 1.0]])
    state = CamCalibState(video_id="v", label="c", R=np.eye(3), t=np.zeros((3, 1)), K=K, K_orig=K.copy(),
                          dist=np.zeros((1, 4)), fisheye=False, file_path="", first_frame=0, last_frame=0)

    class Sync:
        def frame_to_global_time(self, frame, svid):
            return frame / 100.0

    class Pose:
        def __init__(self, *_):
            pass

        def joint_frames(self, t):
            return {"prop_root": np.eye(4)}

    tracklets = {1: {f: (962.0, 540.0) for f in range(6)},      # on the slot
                 2: {f: (1060.0, 540.0) for f in range(6)},     # near the object, too far to be the slot
                 3: {f: (1500.0, 540.0) for f in range(6)},     # scenery
                 4: {f: (960.0, 540.0) for f in range(2)}}      # too short
    monkeypatch.setattr(proposals, "load_camera_states", lambda *_: {"cam": state})
    monkeypatch.setattr(proposals, "load_run_timing", lambda *_: (Sync(), {"cam": "v"}))
    monkeypatch.setattr(proposals, "frame_range", lambda *_: (0, 10))
    monkeypatch.setattr(proposals, "collect_tracklets", lambda *_: tracklets)
    monkeypatch.setattr(proposals, "BodyPose", Pose)
    monkeypatch.setattr(proposals, "load_placements",
                        lambda _: [SlotPlacement("dot0", "prop_root", np.array([0.0, 0.0, 2.0]), None)])
    conn = sqlite3.connect(":memory:")
    conn.executescript("CREATE TABLE camera_instances (id, label); INSERT INTO camera_instances VALUES ('cam', 'c');"
                       "CREATE TABLE capture_videos (id, shot_id, camera_mode_id, intrinsics_calibration_id);"
                       "CREATE TABLE camera_modes (id, width_px, height_px);"
                       "CREATE TABLE intrinsics_calibrations (id, image_width, image_height);")

    rows = proposals.propose(conn, "shot", "det", None, "run", "slots.yaml", 0.0, 0.1, max_cost_px=25.0)

    assert {r.tracklet_id: r.slot for r in rows} == {1: "dot0", 2: None}
