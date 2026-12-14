# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The skeleton viewer projects and draws a posed skeleton in both of its views."""

import numpy as np
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from app.ui.skeleton_view import (RunScene, SceneCamera, SkeletonViewWindow, ViewCamera,
                                  orbit_camera)
from posetrak.db.skeleton_layout import SkeletonLayout

_YAML = """
name: two-bone
joints:
  - {name: hips, type: root, offset: [0, 0, 1], bone_tip_offset: [0, 0.2, 0]}
  - {name: spine1, parent: hips, type: spherical, offset: [0, 0.2, 0], bone_tip_offset: [0, 0.3, 0]}
markers:
  - {name: m, parent: spine1, offset: [0.05, 0.1, 0]}
"""


def _scene() -> RunScene:
    layout = SkeletonLayout(_YAML)
    states = []
    for x in (0.0, 0.5):
        v = np.zeros(12 + 2 * layout.n_dof)
        v[0] = x
        states.append(v.astype("<f8").tobytes())
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    # Looking along +y at the subject from 3 m, image y down = world -z.
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    cam = ViewCamera(R, -R @ np.array([0, -3.0, 1.2]), K, (640, 480), np.zeros((1, 5)))
    return RunScene(layout, np.array([0.0, 1.0]), states, [SceneCamera("front", cam)])


def test_orbit_camera_sees_its_target_at_the_image_centre():
    cam = orbit_camera(np.array([1.0, 2.0, 1.0]), 0.7, 0.3, 4.0, (800, 600))
    px, depth = cam.project(np.array([[1.0, 2.0, 1.0]]))
    np.testing.assert_allclose(px[0], [400, 300], atol=1e-6)
    np.testing.assert_allclose(depth, [4.0])


def test_window_draws_the_skeleton_in_both_views_and_follows_the_slider():
    app = QApplication.instance() or QApplication([])
    window = SkeletonViewWindow(_scene())
    window.resize(1000, 500)
    window.show()
    app.processEvents()

    video = window.video.render_image()
    blank = QImage(video.size(), video.format())
    blank.fill(QColor(60, 60, 60))
    assert video != blank
    first = window.orbit.grab().toImage()
    window.slider.setValue(1)
    app.processEvents()
    assert window.state.step == 1
    assert window.orbit.grab().toImage() != first
    window.close()
