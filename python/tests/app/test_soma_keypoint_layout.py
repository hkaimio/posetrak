# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A SOMA-77 sequence in the keypoint views and editing: names, lines, arms and edit widths."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from app.pose.db_cache import (
    clear_disabled_hand_edits,
    read_observations_with_edits,
    update_single_keypoint_edit,
    write_observation_edit,
)
from app.pose.kp_models import SOMA77, get_pose_model
from app.pose.person_preview import edges_for
from app.pose.timeline_status import read_timeline_status, STATUS_GREY
from posetrak.db.observation_merge import appended_hand_slots
from posetrak.detection import pose_models as specs


@pytest.mark.parametrize("stored", ["soma77-vitpose-h", "soma77-dinov3-vitpose", "SOMA77"])
def test_every_stored_soma_model_name_resolves(stored):
    model = get_pose_model(stored)
    assert model is SOMA77
    assert [model.name_of(i) for i in model.limb_chain_indices("Left arm")] == [
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
    assert model.name_of(70) == "LeftToeBase"
    assert (model.name_of(77), model.name_of(98)) == ("left_hand_root", "right_hand_root")


def test_soma_lines_arms_and_hand_passes():
    assert (67, 68) in SOMA77.edges and (5, 7) not in SOMA77.edges   # shin line; no COCO arm line
    assert (77, 78) in SOMA77.edges and (77, 94) in SOMA77.edges and (117, 118) in SOMA77.edges
    assert SOMA77.hand_side_of(14) == SOMA77.hand_side_of(13) == "left"
    assert SOMA77.hand_side_of(42) == "right"
    assert SOMA77.hand_side_of(9) is None      # COCO's left wrist index is a SOMA eye
    assert (67, 68) in [tuple(sorted(e)) for e in edges_for(77)]


@pytest.fixture
def db():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        "CREATE TABLE pose_observations (sequence_id, camera_instance_id, video_frame, source, kp_blob);"
        "CREATE TABLE pose_observation_edits (id, sequence_id, camera_instance_id, video_frame, kp_blob,"
        " kp_mask, UNIQUE (sequence_id, camera_instance_id, video_frame));"
        "CREATE TABLE pose_sequence_keypoints (sequence_id, obs_source, keypoint_idx, name, source);")

    def row(frame, source, n):
        kp = np.ones((n, 3), dtype=np.float32)
        conn.execute("INSERT INTO pose_observations VALUES ('s', 'c', ?, ?, ?)", (frame, source, kp.tobytes()))

    row(1, "body", 77)
    row(2, "body", 77)
    row(2, "hand_r", 21)
    for source, spec, side in (("body", specs.SOMA77, ""), ("hand_l", specs.HAND21, "left"),
                               ("hand_r", specs.HAND21, "right")):
        conn.executemany("INSERT INTO pose_sequence_keypoints VALUES ('s', ?, ?, ?, ?)",
                         [(source, i, name, tag) for i, name, tag in spec.manifest_rows(side)])
    return conn


def _edit(n, slot):
    kp = np.zeros((n, 3), dtype=np.float32)
    kp[slot, 2] = 1.0   # rejected
    mask = bytearray((n + 7) // 8)
    mask[slot // 8] |= 1 << (slot % 8)
    return kp, bytes(mask)


def test_body_wide_edits_are_read_and_new_edits_cover_the_hands(db):
    write_observation_edit(db, "s", "c", 1, *_edit(77, 14))
    obs = read_observations_with_edits(db, "s", "c")
    assert obs[1].shape[0] == obs[2].shape[0] == 119
    assert obs[1][14, 2] == 0.0 and obs[1][13, 2] == 1.0
    assert read_timeline_status(db, "s", "c")[1][14] != read_timeline_status(db, "s", "c")[1][13]
    assert read_timeline_status(db, "s", "c")[1][100] == STATUS_GREY

    # editing a hand slot widens the body-wide row and keeps what it held
    update_single_keypoint_edit(db, "s", "c", 1, 100, 5.0, 6.0)
    blob = db.execute("SELECT kp_blob FROM pose_observation_edits WHERE video_frame = 1").fetchone()[0]
    assert len(blob) == 119 * 12
    obs = read_observations_with_edits(db, "s", "c")
    assert obs[1][14, 2] == 0.0 and tuple(obs[1][100]) == (5.0, 6.0, 1.0)


def test_redetection_clears_disabled_slots_of_the_appended_hand_only(db):
    update_single_keypoint_edit(db, "s", "c", 2, 99, 0.0, 0.0, is_outlier=True)
    update_single_keypoint_edit(db, "s", "c", 2, 91, 0.0, 0.0, is_outlier=True)   # a left-hand-pass slot
    clear_disabled_hand_edits(db, "s", "c", 2, "right")
    obs = read_observations_with_edits(db, "s", "c")
    assert obs[2][99, 2] == 1.0 and obs[2][91, 2] == 0.0


def test_rejected_keypoint_slots_come_from_the_manifest(db):
    slots = appended_hand_slots(db, "s")
    assert slots["soma77:LeftHand"] == 14
    assert slots["hand21:left_hand_root"] == 77 and slots["hand21:right_hand_root"] == 98
    assert appended_hand_slots(db, "other") == {}
