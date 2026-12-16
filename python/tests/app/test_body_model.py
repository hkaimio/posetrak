# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A body mesh posed by the skeleton: fitting, skinning, and drawing in the 3-D view."""

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QImage

from app.ui.body_model import BODY_MODEL_ENV, BodyModel, BodyRig, find_body_model
from app.ui.skeleton_view import (SkeletonView3D, SkeletonViewPlain, Subject, TrackedScene, ViewCamera, gl_available,
                                 gl_clip_matrix)

_YAML = """
joints:
  - {name: hips, type: root, bone_tip_offset: [0, 0.2, 0]}
  - {name: spine1, parent: hips, type: spherical, offset: [0, 0.2, 0], bone_tip_offset: [0, 0.3, 0]}
"""
# Two bones in the model, the second half as long again as the skeleton's.
_MAPPING = {"root": ("hips", "chest"), "chest": ("spine1", None)}


def _box(lo, hi):
    """Corners (8, 3) and outward counter-clockwise triangles (12, 3) of an axis-aligned box."""
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def _model(chest_head=0.2) -> BodyModel:
    lower, f1 = _box((-0.1, 0.0, -0.05), (0.1, 0.19, 0.05))
    upper, f2 = _box((-0.1, chest_head + 0.01, -0.05), (0.1, chest_head + 0.3, 0.05))
    rest = np.tile(np.eye(4), (2, 1, 1))
    rest[1, 1, 3] = chest_head
    return BodyModel(np.vstack([lower, upper]), np.vstack([f1, f2 + 8]),
                     np.repeat([[0], [1]], 8, axis=0), np.ones((16, 1)),
                     ["root", "chest"], np.array([-1, 0]), rest)


def _layout():
    from posetrak.db.skeleton_layout import SkeletonLayout
    return SkeletonLayout(_YAML)


def _transforms(layout, x=0.0, bend=0.0):
    return layout.compute_joint_transforms({"pos": np.array([x, 0, 0]), "quat": np.array([1.0, 0, 0, 0]),
                                            "joint_angles": {"spine1": np.array([bend, 0, 0])}})


def test_at_rest_the_mesh_stays_and_follows_the_root_and_joint_rotations():
    layout, model = _layout(), _model()
    rig = BodyRig(model, layout, _MAPPING)
    np.testing.assert_allclose(rig.skin(_transforms(layout)), model.vertices, atol=1e-12)
    np.testing.assert_allclose(rig.skin(_transforms(layout, x=0.5)), model.vertices + [0.5, 0, 0], atol=1e-12)
    bent = rig.skin(_transforms(layout, bend=np.pi / 2))
    np.testing.assert_allclose(bent[:8], model.vertices[:8], atol=1e-12)
    # A quarter turn about x takes the chest's up (+y) to +z, about its head at y = 0.2.
    np.testing.assert_allclose(bent[8:, 2].max(), 0.3, atol=1e-12)


def test_a_bone_is_scaled_along_itself_to_the_skeletons_length_but_not_a_leaf():
    layout, model = _layout(), _model(chest_head=0.3)  # the model's lower bone: 0.3 long
    rig = BodyRig(model, layout, _MAPPING)
    assert rig.fitted_lengths[0] == pytest.approx(0.2) and rig.rest_lengths[0] == pytest.approx(0.3)
    v = rig.skin(_transforms(layout))
    np.testing.assert_allclose(v[:8, 1].max(), 0.19 * 2 / 3)            # lower box squashed in y
    np.testing.assert_allclose(np.ptp(v[:8, 0]), 0.2)                    # girth kept
    np.testing.assert_allclose(np.ptp(v[8:, 1]), 0.29, atol=1e-12)      # leaf keeps its length
    np.testing.assert_allclose(v[8:, 1].min(), 0.21, atol=1e-12)         # and starts at its joint


def test_a_model_none_of_whose_bones_map_is_refused():
    with pytest.raises(ValueError):
        BodyRig(_model(), _layout(), {"root": ("pelvis", None)})


def _scene():
    layout = _layout()
    v = np.zeros(12 + 2 * layout.n_dof)
    v[2] = 0.8
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # looking along +y, image y down = world -z
    cam = ViewCamera(R, -R @ np.array([0, -3.0, 1.0]), K, (640, 480), np.zeros((1, 5)))
    # The skeleton's rest is Y up; the root's rotation (x by 90 degrees) stands it up in Z-up world.
    v[3] = np.pi / 2
    body = BodyRig(_model(), layout, _MAPPING)
    return TrackedScene([Subject(layout, {0: v.astype("<f8").tobytes()}, {}, body)], {"cam-a": ("front", cam)})


def _gl_view(size=(300, 300)):
    """A 3-D view drawn with OpenGL, or a skipped test where the platform has no OpenGL 3.3.

    Its image is ``grabFramebuffer()``: ``grab()`` leaves out what QPainter draws over the GL frame.
    """
    if not gl_available():
        pytest.skip("no OpenGL 3.3 context (the offscreen platform has none)")
    view = SkeletonView3D()
    view.resize(*size)
    return view


def test_the_3d_view_draws_the_body_only_while_its_layer_is_on(qapp):
    view = _gl_view()
    view.set_scene(_scene())
    view.show_step(0)
    view.set_layers(frozenset())
    bare = view.grabFramebuffer()
    view.set_layers(frozenset({"mesh"}))
    assert view.grabFramebuffer() != bare


def test_without_opengl_the_3d_view_still_draws_the_skeleton(qapp):
    view = SkeletonViewPlain()
    view.resize(300, 300)
    view.set_scene(_scene())
    view.show_step(0)
    view.set_layers(frozenset())
    bare = view.grab().toImage()
    view.set_layers(frozenset({"skeleton", "mesh"}))
    assert view.grab().toImage() != bare


# Off centre in a non-square image, so a wrong principal point, focal length or aspect shows.
_CAM = ViewCamera(np.eye(3), np.array([0, 0, 2.0]), np.array([[420.0, 0, 130], [0, 400, 85], [0, 0, 1]]),
                  (300, 200))


def _render(view, meshes):
    """The view's image in its logical pixels' red channel (H, W), drawing only *meshes*."""
    scene = TrackedScene([], {})
    scene.bodies = lambda step: meshes
    view.scene, view.step, view.target = scene, 0, np.zeros(3)
    view.camera = lambda: _CAM
    img = view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGB888)
    ratio = img.width() / view.width()
    w, h = img.width(), img.height()
    red = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine())[:, :3 * w:3]
    return red.astype(float), ratio


def test_the_gl_projection_is_the_view_cameras():
    X = np.random.default_rng(1).uniform([-1, -1, 0.5], [1, 1, 4], (50, 3))
    px, depth = _CAM.project(X)
    clip = np.c_[X, np.ones(len(X))] @ gl_clip_matrix(_CAM).T
    ndc = clip[:, :3] / clip[:, 3:]
    w, h = _CAM.size
    np.testing.assert_allclose(np.c_[(ndc[:, 0] + 1) * w / 2, (1 - ndc[:, 1]) * h / 2], px, atol=1e-6)
    assert (np.abs(ndc[:, 2]) < 1).all()


def test_the_rendered_mesh_lands_where_the_camera_projects_it(qapp):
    view = _gl_view(_CAM.size)
    # A square facing the camera, off the image centre, outward (counter-clockwise) towards it.
    v = np.array([[0.1, -0.2, 0], [0.4, -0.2, 0], [0.4, 0.05, 0], [0.1, 0.05, 0]])
    f = np.array([[0, 2, 1], [0, 3, 2]])
    bare, ratio = _render(view, [])
    drawn, _ = _render(view, [(v, f)])
    weight = np.abs(drawn - bare)
    weight /= weight.max()
    ys, xs = np.mgrid[:weight.shape[0], :weight.shape[1]]
    centre = np.array([(weight * (xs + 0.5)).sum(), (weight * (ys + 0.5)).sum()]) / weight.sum() / ratio
    px, _ = _CAM.project(v)
    assert np.abs(centre - px.mean(0)).max() < 0.5
    area = weight.sum() / ratio**2
    assert area == pytest.approx(np.ptp(px[:, 0]) * np.ptp(px[:, 1]), rel=0.03)


def test_the_mesh_is_uniformly_see_through_where_it_overlaps_itself(qapp):
    view = _gl_view(_CAM.size)
    v, f = _box((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    x, y = (int(c) for c in _CAM.project(np.zeros((1, 3)))[0][0])
    bare, ratio = _render(view, [])
    one, _ = _render(view, [(v, f)])
    two, _ = _render(view, [(v, f), (v + [0, 0, 0.05], f)])
    at = round(y * ratio), round(x * ratio)
    assert 0.3 < (one[at] - bare[at]) / (225 - bare[at]) < 0.7  # about half opacity
    assert two[at] == pytest.approx(one[at], abs=2)


def test_a_real_body_model_fits_the_default_skeleton(monkeypatch):
    path = find_body_model()
    if path is None:
        pytest.skip(f"no body model file: set ${BODY_MODEL_ENV}")
    from posetrak.db.skeleton_layout import SkeletonLayout
    skeleton = Path(__file__).parents[2] / "posetrak" / "data" / "skeletons" / "default_male.yaml"
    layout = SkeletonLayout(skeleton.read_text(encoding="utf-8"))
    rig = BodyRig(BodyModel.load(path), layout)
    T = _transforms(layout)
    # Every joint has a bone that follows it; SOMA-X's one neck bone may span both neck joints.
    assert set(rig.mapped.values()) <= set(T) and set(T) - set(rig.mapped.values()) <= {"neck2"}
    G = rig.bone_matrices(T)
    for b, joint in rig.mapped.items():
        head = G[b, :, :3] @ rig.model.bone_rest[b, :3, 3] + G[b, :, 3]
        np.testing.assert_allclose(head, T[joint][:3, 3], atol=1e-9)
    assert np.isfinite(rig.skin(T)).all()
