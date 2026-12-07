# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""timeline_nav.py — navigation rules the timelines of the main application share.

The keypoint timeline of the person and object views and the dope sheet of the dot view zoom, step
and show time the same way; the rules live here so that they stay the same:

* Ctrl+wheel zooms by :data:`ZOOM_IN` / :data:`ZOOM_OUT` around the playhead, not the cursor;
* the plain wheel scrolls the rows;
* a drag in the ruler scrubs;
* Left and Right step a frame, with Shift ten frames;
* times are shown as ``12.345 s``;
* panning an image view stops at the image edge, with a black margin (:func:`slid_into_extent`).
"""
from __future__ import annotations

ZOOM_IN = 0.8
ZOOM_OUT = 1.25
STEP_FRAMES = 1
STEP_FRAMES_SHIFT = 10


def fmt_time(s: float | None) -> str:
    """A time in seconds as the views show it."""
    return f"{s:.3f} s" if s is not None else "—"


def wheel_zoom_factor(angle_y: float) -> float:
    """The factor a Ctrl+wheel turn scales the visible span by (below 1 zooms in)."""
    return ZOOM_IN if angle_y > 0 else ZOOM_OUT


def zoomed_window(start: float, end: float, limit_start: float, limit_end: float, anchor: float, factor: float,
                  min_span: float) -> tuple[float, float]:
    """The window [start, end] scaled by *factor* so that *anchor* keeps its place in it, no smaller than
    *min_span*, no larger than the limits and inside them."""
    span = max(end - start, 1e-9)
    new_span = max(min_span, min(limit_end - limit_start, span * factor))
    new_start = anchor - (anchor - start) / span * new_span
    new_start = max(limit_start, min(new_start, limit_end - new_span))
    return new_start, new_start + new_span


PAN_MARGIN = 0.15   # fraction of the view that may lie beyond the image edge when panning


def slid_into_extent(view: tuple, extent: tuple, margin: float = PAN_MARGIN) -> tuple:
    """*view* (x0, y0, x1, y1) moved, never resized, so that it leaves the *extent* by at most *margin* of
    its own size on each axis. Panning to an edge then shows a black margin and stops there; a view
    larger than the extent plus margins is centred on it."""
    out = []
    for a0, a1, e0, e1 in ((view[0], view[2], extent[0], extent[2]), (view[1], view[3], extent[1], extent[3])):
        w = a1 - a0
        lo, hi = e0 - margin * w, e1 - w + margin * w
        a0 = (e0 + e1 - w) / 2 if lo > hi else min(max(a0, lo), hi)
        out.append((a0, a0 + w))
    return out[0][0], out[1][0], out[0][1], out[1][1]
