# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The armature: where its bones end, and that the 3-D view and a camera cell draw it."""

import sqlite3

import numpy as np
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from app.ui.content_panels import _ImageCanvas
from app.ui.skeleton_view import (Subject, TrackedScene, ViewCamera, orbit_camera, paint_scene,
                                  make_skeleton_view, skeleton_primitives)
from posetrak.db.load_session import _load_skeleton_yaml_for_run
from posetrak.db.skeleton_layout import SkeletonLayout

_YAML = """
name: two-bone
joints:
  - {name: hips, type: root, offset: [0, 0, 1], bone_tip_offset: [0, 0.2, 0]}
  - {name: spine1, parent: hips, type: spherical, offset: [0, 0.2, 0], bone_tip_offset: [0, 0.3, 0]}
markers:
  - {name: m, parent: spine1, offset: [0.05, 0.1, 0]}
"""

# A calibrated leg keeps the template's tip offsets: the thigh's tip falls short of the shin.
_LEG = """
joints:
  - {name: hips, type: root, bone_tip_offset: [0, 0.04, 0]}
  - {name: spine, parent: hips, offset: [0, 0.11, 0], bone_tip_offset: [0, 0.2, 0]}
  - {name: thigh, parent: hips, offset: [0.1, -0.03, 0], bone_tip_offset: [0, 0.43, 0]}
  - {name: shin, parent: thigh, offset: [0, 0.48, 0], bone_tip_offset: [0, 0.45, 0]}
  - {name: toe, parent: shin, offset: [0.2, 0.0, 0], bone_tip_offset: [0, 0.05, 0]}
scale_groups:
  - {name: shin_len, joints: [shin]}
"""


def _scene() -> TrackedScene:
    layout = SkeletonLayout(_YAML)
    states = {}
    for step, x in enumerate((0.0, 0.5)):
        v = np.zeros(12 + 2 * layout.n_dof)
        v[0] = x
        states[step] = v.astype("<f8").tobytes()
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    # Looking along +y at the subject from 3 m, image y down = world -z.
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    cam = ViewCamera(R, -R @ np.array([0, -3.0, 1.2]), K, (640, 480), np.zeros((1, 5)))
    return TrackedScene([Subject(layout, states, {"m": "marker"})], {"cam-a": ("front", cam)})


def test_orbit_camera_sees_its_target_at_the_image_centre():
    cam = orbit_camera(np.array([1.0, 2.0, 1.0]), 0.7, 0.3, 4.0, (800, 600))
    px, depth = cam.project(np.array([[1.0, 2.0, 1.0]]))
    np.testing.assert_allclose(px[0], [400, 300], atol=1e-6)
    np.testing.assert_allclose(depth, [4.0])


def test_a_bone_ends_where_the_child_that_continues_it_starts():
    tips = SkeletonLayout(_LEG).bone_tips
    np.testing.assert_allclose(tips["hips"], [0, 0.11, 0])    # the spine, not a thigh
    np.testing.assert_allclose(tips["thigh"], [0, 0.48, 0])   # through the shin's scale slider
    np.testing.assert_allclose(tips["shin"], [0, 0.45, 0])    # the toe is off the bone's axis
    np.testing.assert_allclose(tips["toe"], [0, 0.05, 0])     # a leaf
    assert not any(name.startswith("prismatic") for name in tips)


def test_each_joint_has_one_ball_where_one_bone_ends_and_the_next_starts():
    layout = SkeletonLayout(_YAML)
    T = layout.compute_joint_transforms(layout.decode_state_blob(_scene().subjects[0].states[0]))
    balls = [p for p in skeleton_primitives(layout, layout.bone_tips, T) if p[0] == "ball"]
    centres = sorted(tuple(np.round(b[1][0], 6).tolist()) for b in balls)
    # The hips' root, the joint between hips and spine1 (the larger bone's ball), spine1's end.
    assert centres == [(0, 0, 0), (0, 0.2, 0), (0, 0.5, 0)]
    assert {round(b[2], 6) for b in balls if b[1][0][1] == 0.2} == {round(0.07 * 0.3, 6)}


def _image(view):
    """What a 3-D view shows; of an OpenGL one, ``grab()`` leaves out what QPainter draws."""
    return view.grabFramebuffer() if isinstance(view, QOpenGLWidget) else view.grab().toImage()


def test_the_3d_view_draws_the_skeleton_follows_the_step_and_its_layers(qapp):
    view = make_skeleton_view()
    view.resize(400, 300)
    view.set_scene(_scene())
    view.show_step(0)
    view.show()
    qapp.processEvents()
    first = _image(view)
    view.show_step(1)
    moved = _image(view)
    assert moved != first
    view.set_layers(frozenset({"predicted", "marker"}))
    assert _image(view) != moved
    view.show_step(None)
    assert view.scene.primitives(1, armature=False) == []
    view.close()


def test_a_camera_cell_draws_the_armature_over_its_image(qapp):
    scene = _scene()
    canvas = _ImageCanvas(min_h=100)
    canvas.resize(320, 240)
    black = QPixmap(640, 480)
    black.fill(QColor(0, 0, 0))
    canvas.show_image(black, 0.0, 0.0, 1.0)
    canvas.set_overlay(None, None, None, None, True, True)
    blank = canvas.grab().toImage()
    canvas.set_overlay(None, None, (scene.cameras["cam-a"][1], scene.primitives(0)), None, True, True)
    assert canvas.grab().toImage() != blank


def test_each_subject_of_a_run_has_its_own_skeleton():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        "CREATE TABLE skeletons(id TEXT, yaml_content TEXT);"
        "CREATE TABLE tracking_runs(id TEXT, skeleton_id TEXT);"
        "CREATE TABLE tracking_run_persons(run_id TEXT, person_id INTEGER, skeleton_id TEXT);"
        "INSERT INTO skeletons VALUES ('s0', 'zero'), ('s1', 'one');"
        "INSERT INTO tracking_runs VALUES ('r', 's0');"
        "INSERT INTO tracking_run_persons VALUES ('r', 1, 's1');")
    assert _load_skeleton_yaml_for_run(conn, "r") == "zero"
    assert _load_skeleton_yaml_for_run(conn, "r", 1) == "one"


def test_a_bone_draws_only_the_faces_turned_towards_the_eye():
    class Painter:
        def __getattr__(self, _name):
            return lambda *a, **k: self.__dict__.setdefault("n", []).append(_name)

    layout = SkeletonLayout(_YAML)
    T = layout.compute_joint_transforms(layout.decode_state_blob(_scene().subjects[0].states[0]))
    tri = [p for p in skeleton_primitives(layout, layout.bone_tips, T) if p[0] == "tri"][:8]
    for yaw in (0.0, 1.0, 2.5, 4.0):
        painter = Painter()
        paint_scene(painter, orbit_camera(T["hips"][:3, 3] + [0, 0.25, 0], yaw, 0.3, 3.0, (400, 300)), tri)
        assert 0 < painter.__dict__["n"].count("drawPolygon") < 8


def test_vertex_normals_point_out_of_a_closed_mesh():
    from app.ui.skeleton_view import vertex_normals
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])  # counter-clockwise from outside
    n = vertex_normals(v, f)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    assert np.all(((v - v.mean(0)) * n).sum(1) > 0)
