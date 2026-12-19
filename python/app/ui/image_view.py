# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""image_view.py — zoom and pan arithmetic of a camera picture, shared by the dot view's panes and the tool windows.

A *view* is ``[centre x, centre y, source pixels across the widget]`` in picture pixels; ``None`` shows the
whole picture. ``fit_across`` is the across value of the whole picture, ``extent`` the picture's
``(x0, y0, x1, y1)`` and ``size`` the widget's ``(width, height)``.
"""
from __future__ import annotations

from app.ui.timeline_nav import PAN_MARGIN, slid_into_extent, wheel_zoom_factor

MIN_ACROSS = 40.0           # the most the wheel zooms in: picture pixels across the widget
QUERY_RADIUS_PX = 12.0      # screen radius of the area a "why" question covers
QUERY_MIN_IMG_PX = 3.0      # the area never covers fewer picture pixels than this radius


def fit_across(picture_w: float, picture_h: float, width: float, height: float) -> float:
    """Picture pixels across the widget when the whole picture is aspect-fitted into it."""
    return max(picture_w, picture_h * width / max(height, 1.0))


def area_radius_img(scale: float) -> float:
    """The picture-pixel radius of the query circle at *scale* widget pixels per picture pixel."""
    return max(QUERY_MIN_IMG_PX, QUERY_RADIUS_PX / max(scale, 1e-9))


def slid_view(extent: tuple, size: tuple, cx: float, cy: float, across: float, current=None) -> list[float]:
    """The view moved, never resized, so that it leaves the picture by at most the pan margin. A widget not laid
    out, or a view that does not fit the picture, keeps *current* (or the view asked for)."""
    width, height = size
    if width < 2 or height < 2:
        return list(current or (cx, cy, across))
    h = across * height / width
    ew, eh = extent[2] - extent[0], extent[3] - extent[1]
    if across > ew * (1 + 2 * PAN_MARGIN) or h > eh * (1 + 2 * PAN_MARGIN):
        return list(current or (cx, cy, across))
    x0, y0, x1, y1 = slid_into_extent((cx - across / 2, cy - h / 2, cx + across / 2, cy + h / 2), extent)
    return [(x0 + x1) / 2, (y0 + y1) / 2, across]


def wheel_view(extent: tuple, size: tuple, view: tuple, fit: float, pos: tuple, angle_y: float, current=None):
    """The view after a wheel turn at widget position *pos*, the picture point under it kept in place; None when
    the result shows the whole picture."""
    cx, cy, across = view
    scale = size[0] / across
    new = min(max(across * wheel_zoom_factor(angle_y), MIN_ACROSS), fit)
    ux, uy = cx + (pos[0] - size[0] / 2) / scale, cy + (pos[1] - size[1] / 2) / scale
    k = new / across
    # A widget taller than the picture's aspect never fits the pan-margin test; the zoom is then taken as asked,
    # not kept at the old view (which would make every turn after the first a no-op).
    moved = slid_view(extent, size, ux - (ux - cx) * k, uy - (uy - cy) * k, new, None)
    return None if new >= fit else moved
