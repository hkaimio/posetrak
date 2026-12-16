# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A body mesh posed by the skeleton: fitting, skinning, and drawing in the views."""

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap

from app.ui.body_model import BODY_MODEL_ENV, BodyModel, BodyRig, find_body_model, paint_mesh
from app.ui.content_panels import _ImageCanvas
from app.ui.skeleton_view import SkeletonView3D, Subject, TrackedScene, ViewCamera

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


def test_a_camera_cell_draws_the_body_over_its_image(qapp):
    scene = _scene()
    canvas = _ImageCanvas(min_h=100)
    canvas.resize(320, 240)
    black = QPixmap(640, 480)
    black.fill(QColor(0, 0, 0))
    canvas.show_image(black, 0.0, 0.0, 1.0)
    canvas.set_overlay(None, None, None, None, True, True)
    blank = canvas.grab().toImage()
    canvas.set_overlay(None, None, None, None, True, True, bodies=(scene.cameras["cam-a"][1], scene.bodies(0)))
    drawn = canvas.grab().toImage()
    chest = drawn.pixelColor(160, 105)  # the upper box, at half scale
    assert drawn != blank and chest.blue() > 40


def test_the_3d_view_draws_the_body_only_while_its_layer_is_on(qapp):
    view = SkeletonView3D()
    view.resize(300, 300)
    view.set_scene(_scene())
    view.show_step(0)
    view.set_layers(frozenset())
    bare = view.grab().toImage()
    view.set_layers(frozenset({"mesh"}))
    assert view.grab().toImage() != bare


def test_the_mesh_is_uniformly_see_through_where_it_overlaps_itself(qapp):
    v, f = _box((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    cam = ViewCamera(np.eye(3), np.array([0, 0, 2.0]), np.array([[400.0, 0, 50], [0, 400, 50], [0, 0, 1]]), (100, 100))

    def centre(vertices, faces):
        img = QImage(100, 100, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor(0, 0, 0))
        p = QPainter(img)
        paint_mesh(p, cam, vertices, faces, QColor(200, 200, 200), 0.5)
        p.end()
        return img.pixelColor(50, 50).red()

    one = centre(v, f)
    assert 50 < one < 110  # half opacity
    assert centre(np.vstack([v, v + [0, 0, 0.05]]), np.vstack([f, f + 8])) == pytest.approx(one, abs=2)


def test_a_real_body_model_fits_the_default_skeleton(monkeypatch):
    path = find_body_model()
    if path is None:
        pytest.skip(f"no body model file: set ${BODY_MODEL_ENV}")
    from posetrak.db.skeleton_layout import SkeletonLayout
    skeleton = Path(__file__).parents[2] / "posetrak" / "data" / "skeletons" / "default_male.yaml"
    layout = SkeletonLayout(skeleton.read_text(encoding="utf-8"))
    rig = BodyRig(BodyModel.load(path), layout)
    T = _transforms(layout)
    assert set(rig.mapped.values()) == set(T)  # every joint has a bone that follows it
    G = rig.bone_matrices(T)
    for b, joint in rig.mapped.items():
        head = G[b, :, :3] @ rig.model.bone_rest[b, :3, 3] + G[b, :, 3]
        np.testing.assert_allclose(head, T[joint][:3, 3], atol=1e-9)
    assert np.isfinite(rig.skin(T)).all()
