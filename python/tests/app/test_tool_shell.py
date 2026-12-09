# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The tool-window shell: layouts, zoom, the query radius, bands, progress, and a demo tool that fills each part."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from app.ui import tool_shell as ts
from app.ui.image_view import area_radius_img


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def picture(w=640, h=360, colour="#406080") -> QImage:
    image = QImage(w, h, QImage.Format_RGB32)
    image.fill(QColor(colour))
    return image


def wheel(view, pos, delta=120):
    view.wheelEvent(QWheelEvent(QPointF(pos), QPointF(pos), QPoint(), QPoint(0, delta), Qt.NoButton, Qt.NoModifier,
                                Qt.NoScrollPhase, False))


# --- layouts -------------------------------------------------------------------------------------------


def test_one_layout_shows_only_the_focus():
    cells = ts.stage_cells("one", 3, 1, 800, 600, 16 / 9)
    assert [c.isEmpty() for c in cells] == [True, False, True]
    assert (cells[1].width(), cells[1].height()) == (800, 600)


def test_thumbnails_sit_in_one_row_under_the_large_camera():
    cells = ts.stage_cells("one + thumbnails", 4, 0, 800, 600, 16 / 9)
    assert cells[0].bottom() == pytest.approx(cells[1].top())
    assert {c.top() for c in cells[1:]} == {cells[1].top()}
    assert sum(c.width() for c in cells[1:]) == pytest.approx(800)
    assert max(c.bottom() for c in cells) == pytest.approx(600)


@pytest.mark.parametrize("n,shape", [(1, (1, 1)), (4, (2, 2)), (6, (2, 3))])
def test_grid_fills_the_pane_for_the_aspect(n, shape):
    assert ts.grid_shape(n, 1200, 500, 16 / 9) == shape


def test_grid_cells_cover_the_pane_without_scrolling():
    cells = ts.stage_cells("grid", 6, 0, 900, 600, 16 / 9)
    assert all(c.right() <= 900 + 1e-6 and c.bottom() <= 600 + 1e-6 for c in cells)


def test_picture_is_aspect_fitted_without_margin_on_the_tight_axis():
    r = ts.fit_rect(640, 360, ts.QRectF(0, 0, 320, 400))
    assert r.width() == pytest.approx(320) and r.height() == pytest.approx(180)


# --- zoom and the query area ---------------------------------------------------------------------------


def test_area_radius_is_twelve_screen_pixels_in_picture_pixels_and_at_least_three():
    assert area_radius_img(1.0) == 12.0
    assert area_radius_img(0.5) == 24.0          # zoomed out covers more of the picture
    assert area_radius_img(4.0) == 3.0           # zoomed in: 12/4, the floor
    assert area_radius_img(10.0) == 3.0


def test_wheel_zooms_at_the_cursor_and_double_click_fits(qapp):
    v = ts.ImageView("a")
    v.resize(640, 360)
    v.set_image(picture())
    assert v.view is None and v.scale() == pytest.approx(1.0)
    point = v.to_image(QPointF(100, 80))
    wheel(v, QPoint(100, 80))
    assert v.view is not None and v.scale() > 1.0
    after = v.to_image(QPointF(100, 80))
    assert after == pytest.approx(point, abs=1e-6)       # the point under the cursor stays
    assert v.query_radius() < 12.0
    v.set_image(picture(colour="#ffffff"))               # new content: zoom kept
    assert v.view is not None
    QTest.mouseDClick(v, Qt.LeftButton, Qt.NoModifier, QPoint(10, 10))
    assert v.view is None and v.scale() == pytest.approx(1.0)


def test_zooming_out_past_the_whole_picture_fits(qapp):
    v = ts.ImageView("a")
    v.resize(320, 180)
    v.set_image(picture())
    wheel(v, QPoint(10, 10), -120)
    assert v.view is None


def test_hover_reports_the_area_in_picture_pixels_and_a_click_does_not_pin(qapp):
    v = ts.ImageView("a")
    v.resize(320, 180)                                  # scale 0.5
    v.set_image(picture())
    got = []
    v.hovered.connect(lambda *a: got.append(("hover", *a)))
    QTest.mouseMove(v, QPoint(160, 90))
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, QPoint(160, 90))
    assert got[-1] == ("hover", pytest.approx(320.0), pytest.approx(180.0), pytest.approx(24.0))
    assert not hasattr(v, "pinned")


# --- bands, progress, legend ---------------------------------------------------------------------------


def test_bands_are_one_row_each_and_clipped_to_the_range():
    bands = [ts.Band("dots", [(0, 5), (8, 20)]), ts.Band("pose", [(2, 4)])]
    rects = ts.band_rects(bands, 0, 10, 100, 8)
    dots = [r for r, b in rects if b.name == "dots"]
    assert [(r.x(), r.width()) for r in dots] == [(0, 50), (80, 20)]      # the second span is cut at 10 s
    assert [(r.y(), r.x(), r.width()) for r, b in rects if b.name == "pose"] == [(8, 20, 20)]


def test_progress_text_gives_left_only_after_five_percent():
    assert ts.progress_text(102, 0.04, "preparing backgrounds 2/6") == "1:42 elapsed · preparing backgrounds 2/6"
    assert ts.progress_text(102, 0.04) == "1:42 elapsed"
    assert ts.progress_text(102, 0.6) == "1:42 elapsed · about 1:08 left"
    assert ts.format_clock(3723) == "1:02:03"


def test_progress_line_ticks_with_the_clock(qapp):
    now = [100.0]
    line = ts.ProgressLine(clock=lambda: now[0])
    line.start()
    assert line.text() == "0:00 elapsed"
    line.set_done(0.5)
    now[0] = 160.0
    line._timer.timeout.emit()
    assert line.text() == "1:00 elapsed · about 1:00 left"
    line.stop()
    assert not line._timer.isActive()


def test_legend_click_hides_and_shows_a_class(qapp):
    legend = ts.LegendStrip()
    legend.resize(600, 22)
    legend.set_classes([("candidate", "#00ff00", 17), ("too small", "#ff0000", 525)])
    changes = []
    legend.changed.connect(lambda: changes.append(set(legend.hidden)))
    rect = legend._layout()[1][0]
    QTest.mouseClick(legend, Qt.LeftButton, Qt.NoModifier, rect.center().toPoint())
    QTest.mouseClick(legend, Qt.LeftButton, Qt.NoModifier, rect.center().toPoint())
    assert changes == [{"too small"}, set()]


def test_time_strip_range_fields_are_exact(qapp):
    strip = ts.TimeStrip()
    got = []
    strip.range_changed.connect(lambda a, b: got.append((a, b)))
    strip.start_box.setValue(262.123)
    strip.end_box.setValue(272.5)
    strip.end_box.editingFinished.emit()
    assert got == [(262.123, 272.5)]


def _strip_with_range(qapp):
    strip = ts.TimeStrip()
    strip.resize(1000, 40)
    strip.canvas.resize(1000, 30)
    strip.set_limits(0.0, 100.0)
    strip.set_range(20.0, 60.0)
    return strip


def test_range_handles_are_dragged_on_the_strip(qapp):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QMouseEvent

    strip = _strip_with_range(qapp)
    canvas, got, heads = strip.canvas, [], []
    strip.range_changed.connect(lambda a, b: got.append((a, b)))
    strip.playhead_moved.connect(heads.append)

    def send(kind, x, buttons=Qt.LeftButton):
        pos = QPointF(x, 10)
        event = QMouseEvent(kind, pos, pos, Qt.LeftButton, buttons, Qt.NoModifier)
        {QEvent.MouseButtonPress: canvas.mousePressEvent, QEvent.MouseMove: canvas.mouseMoveEvent,
         QEvent.MouseButtonRelease: canvas.mouseReleaseEvent}[kind](event)

    send(QEvent.MouseButtonPress, 203)                  # within reach of the start line at 200 px
    send(QEvent.MouseMove, 300)
    assert strip.range == (30.0, 60.0) and strip.start_box.value() == 30.0 and got == []      # fields follow, nothing is emitted yet
    send(QEvent.MouseButtonRelease, 300, Qt.NoButton)
    assert got == [(30.0, 60.0)] and not heads
    send(QEvent.MouseButtonPress, 598)                  # the end line
    send(QEvent.MouseMove, 150)                         # dragged past the start: the handles trade places
    send(QEvent.MouseButtonRelease, 150, Qt.NoButton)
    assert strip.range == (15.0, 30.0) and got[-1] == (15.0, 30.0)
    send(QEvent.MouseButtonPress, 800)                  # away from both lines it scrubs the playhead
    send(QEvent.MouseButtonRelease, 800, Qt.NoButton)
    assert heads and heads[-1] == pytest.approx(80.0) and strip.range == (15.0, 30.0)


# --- the demo tool -------------------------------------------------------------------------------------


def make_demo(qapp) -> ts.ToolWindow:
    """A trivial tool: fills the settings column, the cameras, the legend, bands, the why line and progress."""
    w = ts.ToolWindow("Demo")
    w.settings.addRow("Threshold", QLineEdit("235"))
    w.set_cameras(["ace2pro", "gp11", "gp13"])
    for i, n in enumerate(w.stage.views):
        w.stage.set_image(n, picture(colour=["#406080", "#608040", "#804060"][i]))
        w.stage.views[n].progress = 0.3 * (i + 1)
    w.stage.views["gp11"].override = True
    w.legend.set_classes([("candidate", "#00ff00", 17), ("too small", "#ff0000", 525)])
    w.time.set_bands([ts.Band("dots", [(262, 272)]), ts.Band("pose", [(250, 300)], "#c08040")])
    w.query.connect(lambda cam, x, y, r: w.say(f"{cam}: nothing within {r:.0f} px of {x:.0f},{y:.0f}"))
    w.open_with(262.0, 272.0, 265.0, "gp13", limits=(250.0, 300.0))
    w.progress.start()
    w.progress.set_done(0.5)
    return w


def test_demo_tool_fills_every_part_and_follows_the_layout_buttons(qapp):
    w = make_demo(qapp)
    assert w.stage.focus == "gp13" and w.camera_label.text() == "gp13"
    assert [v.isVisible() for v in w.stage.views.values()] == [True, True, True]
    assert [v.thumbnail for v in w.stage.views.values()] == [True, True, False]
    w.layout_buttons["one"].click()
    assert [v.isVisible() for v in w.stage.views.values()] == [False, False, True]
    w.layout_buttons["grid"].click()
    assert all(v.isVisible() and not v.thumbnail for v in w.stage.views.values())
    w.layout_buttons["one + thumbnails"].click()
    QTest.mouseClick(w.stage.views["ace2pro"], Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))      # a thumbnail swaps in
    assert w.stage.focus == "ace2pro" and w.camera_label.text() == "ace2pro"
    large = w.stage.views["ace2pro"]
    QTest.mouseMove(large, QPoint(50, 50))
    assert "ace2pro: nothing within" in w.why.text()
    w.close()


def test_demo_screens_render_offscreen(qapp, tmp_path):
    """Writes one picture per layout; the report's screenshots are made this way."""
    w = make_demo(qapp)
    for mode in ts.LAYOUTS:
        w.layout_buttons[mode].click()
        qapp.processEvents()
        assert w.grab().save(str(tmp_path / f"{mode.replace(' + ', '-')}.png"))
    w.close()


def test_a_field_left_unchanged_keeps_the_exact_range(qapp):
    strip = ts.TimeStrip()
    strip.set_range(252.9083, 305.8831)
    got = []
    strip.range_changed.connect(lambda a, b: got.append((a, b)))
    strip.start_box.editingFinished.emit()
    assert got == [(252.9083, 305.8831)] and strip.start_box.decimals() == 3


def test_range_choice_follows_the_range_and_a_pick_sets_it(qapp):
    from app.ui.tool_shell import TimeStrip

    strip = TimeStrip()
    strip.set_limits(0, 100)
    strip.set_range(10, 20)
    seen = []
    strip.range_changed.connect(lambda a, b: seen.append((a, b)))
    strip.set_choices([("one", (10.0, 20.0), True), ("two", (30.0, 40.0), True), ("none", (50.0, 60.0), False)])
    assert [strip.choice.itemText(i) for i in range(strip.choice.count())] == ["one", "two", "none", "Custom"]
    assert strip.choice.currentText() == "one"
    strip.choice.activated.emit(1)
    assert strip.range == (30.0, 40.0) and seen == [(30.0, 40.0)] and strip.choice.currentText() == "two"
    strip.set_range(31, 40)
    assert strip.choice.currentText() == "Custom"
    strip.set_range(10, 20)
    assert strip.choice.currentText() == "one"


def test_status_error_is_red_and_cleared_by_the_next_text(qapp):
    w = make_demo(qapp)
    w.set_status("Run is off: tick a camera.", error=True)
    assert w.status.error and w.status.text() == "Run is off: tick a camera."
    w.set_status("Ready")
    assert not w.status.error
