# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Re-expressing a marker body in the frame of its marker planes and an axis."""

import numpy as np
import pytest
import yaml

from posetrak.db.db import create_session
from posetrak.db.manage_marker_body import insert_marker_body
from posetrak.db.manage_skeleton import import_skeleton_str
from posetrak.markers import placements
from posetrak.markers.reframe import (
    Frame, frame_from_planes, reframe_in_session, reframe_marker_body_yaml, reframe_rows, reframe_skeleton_yaml)
from tests.db.deletion_session import row


def _square(origin, ex, ey, h=0.05):
    """Corners top-left, top-right, bottom-right, bottom-left of a marker facing ex x ey."""
    o, ex, ey = (np.asarray(v, float) for v in (origin, ex, ey))
    return [[float(a) for a in c] for c in (o - ex * h + ey * h, o + ex * h + ey * h, o + ex * h - ey * h, o - ex * h - ey * h)]


# Marker a faces +z (plane z = 0); marker b faces +x (plane x = 0.05); they meet along the line
# x = 0.05, z = 0, which is along y. The axis is 45 degrees between x and y.
A = _square([0, 0, 0], [1, 0, 0], [0, 1, 0])
B = _square([0.05, 0, -0.06], [0, 1, 0], [0, 0, 1])
BODY = yaml.safe_dump({
    "name": "stick", "units": "meters", "markers": [
        {"name": "a", "type": "aruco", "dictionary": "DICT_4X4_50", "id": "1", "corners": A},
        {"name": "b", "type": "aruco", "dictionary": "DICT_4X4_50", "id": "2", "corners": B},
        {"name": "d0", "type": "reflective_dot", "center": [0.1, 0.2, 0.3], "normal": [0, 0, 1]},
        {"name": "d1", "type": "reflective_dot", "center": [0.3, 0.4, 0.3], "same_face_as": "a"},
    ]}, sort_keys=False)
SKELETON = yaml.safe_dump({
    "name": "stick", "units": "meters",
    "joints": [{"name": "prop_root", "type": "root", "parent": None, "offset": [0, 0, 0]}],
    "input_tracks": [{"id": "prop_dots", "type": "unlabeled_points"}],
    "markers": [{"name": "d0", "parent": "prop_root", "offset": [0.1, 0.2, 0.3], "normal": [0, 0, 1],
                 "track": "prop_dots", "landmark": "d0"},
                {"name": "d1", "parent": "prop_root", "offset": [0.3, 0.4, 0.3], "track": "prop_dots",
                 "landmark": "d1"}]}, sort_keys=False)


def test_frame_has_known_axes():
    report = frame_from_planes(A, B, [0.1, 0.2, 0.3], [0.3, 0.4, 0.3])
    f = report.frame
    assert np.allclose(f.rotation[:, 2], [0, 1, 0])                    # z' = n_a x n_b = z x x
    assert np.allclose(f.rotation[:, 1], [1, 0, 0])                    # axis (1,1,0) without its y part
    assert np.allclose(f.rotation[:, 0], np.cross([1, 0, 0], [0, 1, 0]))
    assert np.allclose(f.origin, [0.05, 0, 0])                         # on the line, level with a's centre
    assert np.isclose(report.normal_angle_deg, 90)
    assert np.isclose(report.axis_off_perpendicular_deg, 45)
    assert np.allclose(f.rotation.T @ f.rotation, np.eye(3)) and np.isclose(np.linalg.det(f.rotation), 1)


def test_body_world_positions_follow_the_pose():
    f = frame_from_planes(A, B, [0.1, 0.2, 0.3], [0.3, 0.4, 0.3]).frame
    new = yaml.safe_load(reframe_marker_body_yaml(BODY, f, "moved"))
    old = yaml.safe_load(BODY)
    assert new["name"] == "moved"
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    r_world, t_world = q * np.sign(np.linalg.det(q)), rng.normal(size=3)
    r_new, t_new = r_world @ f.rotation, t_world + r_world @ f.origin     # the pose moves with the frame
    for mo, mn in zip(old["markers"], new["markers"]):
        for key in ("corners", "center"):
            if key in mo:
                p_old, p_new = np.atleast_2d(mo[key]), np.atleast_2d(mn[key])
                assert np.allclose(p_old @ r_world.T + t_world, p_new @ r_new.T + t_new, atol=1e-8)
        if "normal" in mo:
            assert np.allclose(r_world @ mo["normal"], r_new @ mn["normal"])
    assert new["markers"][3]["same_face_as"] == "a"


def test_skeleton_and_rows_follow():
    f = frame_from_planes(A, B, [0.1, 0.2, 0.3], [0.3, 0.4, 0.3]).frame
    sk = yaml.safe_load(reframe_skeleton_yaml(SKELETON, f, "new", marker_body_definition_id="body2"))
    assert sk["name"] == "new" and sk["generated_from_marker_body"] == "body2"
    assert np.allclose(sk["markers"][0]["offset"], f.point([0.1, 0.2, 0.3]))
    assert "normal" not in sk["markers"][1]
    rows = [placements.Row("d0", "prop_root", (0.1, 0.2, 0.3), (0.0, 0.0, 1.0), source="fitted", n_cameras=3)]
    (r,) = reframe_rows(rows, f)
    assert np.allclose(r.offset, f.point(rows[0].offset)) and np.allclose(r.normal, f.vector((0, 0, 1)))
    assert r.source == "fitted" and r.n_cameras == 3


def test_parallel_planes_and_axis_along_z_are_refused():
    with pytest.raises(ValueError, match="parallel"):
        frame_from_planes(A, _square([0, 0, 1], [1, 0, 0], [0, 1, 0]), [0, 0, 0], [1, 0, 0])
    with pytest.raises(ValueError, match="along"):
        frame_from_planes(A, B, [0, 0, 0], [0, 1, 0])


def test_reframe_in_session_stores_new_rows_and_keeps_old(tmp_path):
    conn = create_session(tmp_path / "session.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    row(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    row(conn, "captures", id="capture", session_id="s", capture_number=1)
    body = insert_marker_body(conn, BODY, name="stick")
    row(conn, "capture_objects", id="thing", capture_id="capture", name="stick", marker_body_definition_id=body)
    base = import_skeleton_str(conn, SKELETON, name="stick")
    old_set = placements.write_set(
        conn, "thing", "import", base, [placements.Row("d0", "prop_root", (0.1, 0.2, 0.3), (0, 0, 1.0))], name="old")
    res = reframe_in_session(conn, body, "moved", ("a", "b"), ("d0", "d1"), skeleton_ids=[base],
                             set_ids=[old_set], object_id="thing")
    assert res.body_id != body
    assert conn.execute("SELECT marker_body_definition_id FROM capture_objects").fetchone()[0] == res.body_id
    assert conn.execute("SELECT count(*) FROM marker_body_definitions").fetchone()[0] == 2
    head, rows = placements.load_set(conn, res.set_ids[old_set])
    assert head.parent_id == old_set and head.base_skeleton_id == res.skeleton_ids[base]
    assert np.allclose(rows[0].offset, res.report.frame.point((0.1, 0.2, 0.3)))
    assert placements.load_set(conn, old_set)[1][0].offset == (0.1, 0.2, 0.3)
    conn.close()
