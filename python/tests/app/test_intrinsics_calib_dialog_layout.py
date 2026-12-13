# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Layout of the intrinsics calibration dialog."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
from PySide6.QtWidgets import QGroupBox

from app.setup.intrinsics_calib_dialog import IntrinsicsCalibDialog


@pytest.mark.parametrize("size", [None, (560, 480)], ids=["default", "small"])
def test_board_settings_are_fully_visible(qapp, size):
    with closing(sqlite3.connect(":memory:")) as conn:
        dlg = IntrinsicsCalibDialog(conn, "mode", "camera")
        dlg.show()
        dlg._pattern_combo.setCurrentIndex(1)  # ChArUco: the most rows
        if size:
            dlg.resize(*size)
        qapp.processEvents()

        for widget in (
            dlg._pattern_combo, dlg._rows, dlg._cols, dlg._square_size,
            dlg._marker_ratio, dlg._aruco_dict_combo,
        ):
            dlg._scroll.ensureWidgetVisible(widget)
            qapp.processEvents()
            assert widget.height() >= widget.sizeHint().height()
            assert widget.visibleRegion().boundingRect().height() == widget.height()
        dlg.close()


def test_notes_are_not_part_of_the_camera_model(qapp):
    with closing(sqlite3.connect(":memory:")) as conn:
        dlg = IntrinsicsCalibDialog(conn, "mode", "camera")
        model = next(b for b in dlg.findChildren(QGroupBox) if b.title() == "Camera model")
        assert not model.isAncestorOf(dlg._notes)
