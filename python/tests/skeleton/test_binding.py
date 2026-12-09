# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sqlite3

import pytest
import yaml

from posetrak.detection.pose_models import HAND21, SOMA77
from posetrak.skeleton import compose
from posetrak.skeleton.binding import missing_pose_models, unfed_markers


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE pose_sequence_keypoints (sequence_id TEXT, obs_source TEXT, keypoint_idx INT,"
              " name TEXT, source TEXT)")
    c.execute("CREATE TABLE pose_observations (sequence_id TEXT, source TEXT)")
    return c


def _manifest(conn, sequence_id, obs_source, rows):
    conn.executemany("INSERT INTO pose_sequence_keypoints VALUES (?, ?, ?, ?, ?)",
                     [(sequence_id, obs_source, i, n, s) for i, n, s in rows])


COCO_ONLY = compose.compose_default("male", ["coco133", "hand21"])
WITH_SOMA = compose.compose_default("male")


def test_a_soma_sequence_needs_the_soma_markers(conn):
    _manifest(conn, "s", "body", SOMA77.manifest_rows())
    assert missing_pose_models(conn, "s", COCO_ONLY) == ["soma77"]
    assert missing_pose_models(conn, "s", WITH_SOMA) is None


def test_a_bare_manifest_name_binds_the_qualified_landmark(conn):
    _manifest(conn, "s", "body", [(i, n, "soma77") for i, n in enumerate(SOMA77.keypoint_names)])
    assert missing_pose_models(conn, "s", WITH_SOMA) is None


def test_a_coco_sequence_binds_a_skeleton_with_keypoint_indices_only(conn):
    _manifest(conn, "s", "body", [(i, f"coco133:k{i}", "coco133") for i in range(133)])
    assert missing_pose_models(conn, "s", COCO_ONLY) is None
    assert missing_pose_models(conn, "s", compose.add_pose_model(COCO_ONLY, "soma77")[0]) is None


def test_hand_rows_bind_through_their_side(conn):
    _manifest(conn, "s", "hand_l", HAND21.manifest_rows("left"))
    assert missing_pose_models(conn, "s", COCO_ONLY) is None
    assert missing_pose_models(conn, "s", WITH_SOMA) is None


def test_a_sequence_without_a_manifest_is_left_to_the_tracker(conn):
    assert missing_pose_models(conn, "s", COCO_ONLY) is None


def test_refined_hand_rows_bind_20_hand_markers_of_the_default_skeleton_whatever_the_body_model():
    # The hand21 manifest of a refined row does not depend on the body model, so a COCO-133 and a SOMA-77
    # run bind the same hand markers (the hand root has none: the wrist marker of the body layer serves).
    landmarks = {m["landmark"] for m in yaml.safe_load(WITH_SOMA)["markers"] if "landmark" in m}
    for side in ("left", "right"):
        bound = [i for i in range(len(HAND21.keypoint_names)) if HAND21.landmark(i, side) in landmarks]
        assert len(bound) == 20 and 0 not in bound


def _unfed(conn, *markers):
    return unfed_markers(conn, "s", [{"name": n, "landmark": lm, "openpose_keypoint": kp, "track": track}
                                     for n, lm, kp, track in markers])


_MARKERS = (("soma", "soma77:Hips", None, None), ("coco_body", "coco133:left_hip", 11, None),
            ("finger", "hand21:left_index_1", 96, None), ("dot", None, None, "dots"))


def test_a_marker_without_a_manifest_slot_is_unfed_unless_it_is_physical(conn):
    _manifest(conn, "s", "body", SOMA77.manifest_rows())
    _manifest(conn, "s", "hand_l", HAND21.manifest_rows("left"))
    assert _unfed(conn, *_MARKERS) == {"coco_body"}


def test_a_hand_row_without_a_manifest_feeds_the_coco_hand_slots(conn):
    _manifest(conn, "s", "body", SOMA77.manifest_rows())
    assert _unfed(conn, *_MARKERS) == {"coco_body", "finger"}
    conn.execute("INSERT INTO pose_observations VALUES ('s', 'hand_l')")
    assert _unfed(conn, *_MARKERS) == {"coco_body"}


def test_a_sequence_without_a_body_manifest_feeds_every_marker(conn):
    _manifest(conn, "s", "kp_candidates", SOMA77.manifest_rows())
    assert _unfed(conn, *_MARKERS) == set()
