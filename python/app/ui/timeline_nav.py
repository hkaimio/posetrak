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
* times are shown as ``12.345 s``.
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
