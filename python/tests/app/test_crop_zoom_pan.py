# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the crop-cell zoom/pan geometry in app.ui.content_panels.

Covers the pure functions behind "Zoom and pan in the camera crop views"
(keypoint-editing-design.md): scaling a view rect around an anchor, panning
it, and computing the full-frame-to-display affine transform (with
clamp-to-available-pixels and fall-back-to-fit behavior). QWidget/QPainter
mechanics (actual wheel/mouse events, paintEvent) follow the project's usual
manual-validation convention and are not covered here.
"""
from __future__ import annotations

from app.ui.content_panels import (
    _compute_view_transform,
    _panned_rect,
    _zoomed_rect,
)


# ---------------------------------------------------------------------------
# _zoomed_rect
# ---------------------------------------------------------------------------

def test_zoomed_rect_zoom_in_shrinks_toward_anchor():
    # 100x100 rect, zoom in 2x centered on its top-left corner (0, 0).
    rect = _zoomed_rect((0, 0, 100, 100), factor=2.0, anchor=(0, 0))
    assert rect == (0, 0, 50, 50)


def test_zoomed_rect_zoom_in_centered_shrinks_symmetrically():
    rect = _zoomed_rect((0, 0, 100, 100), factor=2.0, anchor=(50, 50))
    assert rect == (25, 25, 75, 75)


def test_zoomed_rect_zoom_out_grows():
    rect = _zoomed_rect((25, 25, 75, 75), factor=0.5, anchor=(50, 50))
    assert rect == (0, 0, 100, 100)


def test_zoomed_rect_rejects_degenerate_zoom():
    # Zooming in far enough to go below min_size should be rejected (None),
    # not silently produce a near-zero-area rect.
    rect = _zoomed_rect((0, 0, 100, 100), factor=1000.0, anchor=(50, 50), min_size=20.0)
    assert rect is None


def test_zoomed_rect_accepts_zoom_at_the_min_size_floor():
    # 100px / factor 5 = 20px -- exactly at the floor, still accepted.
    rect = _zoomed_rect((0, 0, 100, 100), factor=5.0, anchor=(50, 50), min_size=20.0)
    assert rect == (40, 40, 60, 60)


# ---------------------------------------------------------------------------
# _panned_rect
# ---------------------------------------------------------------------------

def test_panned_rect_translates_all_corners():
    assert _panned_rect((0, 0, 100, 50), dx=10, dy=-5) == (10, -5, 110, 45)


# ---------------------------------------------------------------------------
# _compute_view_transform
# ---------------------------------------------------------------------------

def test_view_transform_fits_whole_pixmap_when_unzoomed():
    scale, ox, oy, view = _compute_view_transform(
        cell_w=200, cell_h=100, pixmap_extent=(0, 0, 400, 200), zoom_rect=None,
    )
    assert scale == 0.5
    assert view == (0, 0, 400, 200)
    # (0,0) full-frame -> (0,0) display; (400,200) -> (200,100) display.
    assert (0 * scale + ox, 0 * scale + oy) == (0, 0)
    assert (400 * scale + ox, 200 * scale + oy) == (200, 100)


def test_view_transform_uses_zoom_rect_when_it_fully_overlaps():
    scale, ox, oy, view = _compute_view_transform(
        cell_w=100, cell_h=100,
        pixmap_extent=(0, 0, 400, 400),
        zoom_rect=(100, 100, 200, 200),
    )
    assert view == (100, 100, 200, 200)
    assert scale == 1.0  # 100x100 view into a 100x100 cell


def test_view_transform_slides_zoom_rect_back_without_resizing():
    # zoom_rect extends past the pixmap's own extent on the right/bottom: it keeps its size (no zoom change)
    # and may leave the extent by the pan margin only.
    scale, ox, oy, view = _compute_view_transform(
        cell_w=100, cell_h=100,
        pixmap_extent=(0, 0, 300, 300),
        zoom_rect=(200, 200, 400, 400),
    )
    assert view == (130, 130, 330, 330)


def test_view_transform_falls_back_to_fit_when_zoom_rect_has_no_overlap():
    # zoom_rect entirely outside the current frame's pixmap (e.g. an epoch
    # boundary shifted the underlying crop) -- fall back to fit, don't blank.
    scale, ox, oy, view = _compute_view_transform(
        cell_w=100, cell_h=100,
        pixmap_extent=(0, 0, 300, 300),
        zoom_rect=(1000, 1000, 1100, 1100),
    )
    assert view == (0, 0, 300, 300)


def test_view_transform_degenerate_cell_size_does_not_crash():
    scale, ox, oy, view = _compute_view_transform(
        cell_w=0, cell_h=0, pixmap_extent=(0, 0, 100, 100), zoom_rect=None,
    )
    assert scale == 1.0 and ox == 0.0 and oy == 0.0


def test_view_transform_unzoomed_aspect_fill_cannot_exceed_the_pixmap_itself():
    # When zoom_rect is None, `view` starts as the whole pixmap_extent, so
    # expanding it and then clamping back to that same extent is always a
    # no-op -- there's no margin beyond the pixmap to grow into. This is why
    # the aspect fill for the *unzoomed* wide-crop-cache case has to happen
    # earlier, in _load_frame, while the wider cluster crop's extra margin
    # is still available (before _display_crop_result crops the pixmap down
    # to whatever it's handed). This test documents that limit rather than
    # a bug: _compute_view_transform can't manufacture pixels that were
    # never in the pixmap to begin with.
    scale, ox, oy, view = _compute_view_transform(
        cell_w=200, cell_h=200,
        pixmap_extent=(0, 0, 1000, 400),
        zoom_rect=None,
    )
    assert view == (0, 0, 1000, 400)


def test_view_transform_fills_cell_aspect_after_zoom_too():
    # Zooming a mismatched-aspect rect uniformly preserves the mismatch --
    # verify the fill still kicks in post-zoom, not just in the unzoomed
    # default (this was the reported bug: letterboxing persisted after
    # zooming in).
    scale, ox, oy, view = _compute_view_transform(
        cell_w=100, cell_h=100,
        pixmap_extent=(0, 0, 1000, 1000),
        zoom_rect=(400, 300, 600, 500),  # 200x200 zoomed rect, ar=1.0 already
    )
    assert view == (400, 300, 600, 500)  # already square -- no-op case
    # Now a mismatched zoom rect (200 wide x 100 tall, ar=2.0) in a square cell.
    scale, ox, oy, view = _compute_view_transform(
        cell_w=100, cell_h=100,
        pixmap_extent=(0, 0, 1000, 1000),
        zoom_rect=(400, 400, 600, 500),
    )
    vx0, vy0, vx1, vy1 = view
    assert round(vx1 - vx0, 6) == round(vy1 - vy0, 6)  # square cell -> square view


def test_view_transform_aspect_fill_expands_zoom_rect_when_extent_has_margin():
    # Unlike the unzoomed case, a zoom_rect that's a genuine subset of a
    # larger pixmap_extent *does* have real margin to expand into -- e.g.
    # after zooming in, or if the window was resized since the pixmap was
    # loaded and the stored zoom_rect no longer matches the current cell.
    scale, ox, oy, view = _compute_view_transform(
        cell_w=100, cell_h=100,  # square cell
        pixmap_extent=(0, 0, 1000, 1000),  # ample margin around the small zoom_rect
        zoom_rect=(100, 100, 500, 300),  # 400x200, ar=2.0 -- mismatched
    )
    vx0, vy0, vx1, vy1 = view
    assert round(vx1 - vx0, 6) == round(vy1 - vy0, 6)  # grown to square
    assert view == (100, 0, 500, 400)  # grew height using available margin, clamped to extent


def test_view_transform_aspect_fill_clamps_when_extent_lacks_margin():
    # Pixmap extent is itself narrow (100x400) -- expanding to a square
    # cell's aspect wants 400x400, but there's only 100px of width
    # available. Should clamp to what's there (a no-op here, same limit as
    # the unzoomed case above), not crash or overshoot.
    scale, ox, oy, view = _compute_view_transform(
        cell_w=200, cell_h=200,
        pixmap_extent=(0, 0, 100, 400),
        zoom_rect=None,
    )
    assert view == (0, 0, 100, 400)


def _zoomed_canvas(qapp):
    from PySide6.QtGui import QPixmap

    from app.ui.content_panels import _ImageCanvas

    canvas = _ImageCanvas()
    canvas.resize(200, 200)
    canvas.show_image(QPixmap(400, 400), 0.0, 0.0, 1.0)
    canvas._zoom_rect = (100.0, 100.0, 300.0, 300.0)
    return canvas


def _drag(canvas, button, buttons, start, end):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    def ev(kind, pt, b, bs):
        return QMouseEvent(kind, QPointF(*pt), QPointF(*pt), b, bs, Qt.KeyboardModifier.NoModifier)

    canvas.mousePressEvent(ev(QEvent.Type.MouseButtonPress, start, button, buttons))
    canvas.mouseMoveEvent(ev(QEvent.Type.MouseMove, end, Qt.MouseButton.NoButton, buttons))
    canvas.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, end, button, Qt.MouseButton.NoButton))


def test_left_drag_pans_a_zoomed_view_like_the_middle_button(qapp):
    from PySide6.QtCore import Qt

    left = _zoomed_canvas(qapp)
    _drag(left, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, (100, 100), (150, 120))
    mid = _zoomed_canvas(qapp)
    _drag(mid, Qt.MouseButton.MiddleButton, Qt.MouseButton.MiddleButton, (100, 100), (150, 120))
    assert left._zoom_rect == mid._zoom_rect != (100.0, 100.0, 300.0, 300.0)
    assert not left._pan_active


def test_left_drag_does_not_pan_in_edit_mode_or_unzoomed(qapp):
    from PySide6.QtCore import Qt

    edit = _zoomed_canvas(qapp)
    edit.set_edit_mode(True)
    _drag(edit, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, (100, 100), (150, 120))
    assert edit._zoom_rect == (100.0, 100.0, 300.0, 300.0)
    whole = _zoomed_canvas(qapp)
    whole._zoom_rect = None
    _drag(whole, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, (100, 100), (150, 120))
    assert whole._zoom_rect is None


def test_view_transform_pan_to_the_edge_keeps_the_scale():
    scales = set()
    for x0 in (0, 300, 700, 900, 990):
        scale, _ox, _oy, view = _compute_view_transform(
            cell_w=100, cell_h=100, pixmap_extent=(0, 0, 1000, 1000), zoom_rect=(x0, 400, x0 + 100, 500))
        scales.add(scale)
        assert view[2] - view[0] == 100 and view[0] <= 1000 - 100 + 15
    assert scales == {1.0}
