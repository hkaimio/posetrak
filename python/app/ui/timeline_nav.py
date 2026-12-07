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


# Labelled tick spacings of a ruler, in seconds.
LABEL_STEPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0)
MINOR_STEPS = (0.5, 0.1)            # finer ticks drawn when zoomed in, as long as they are this far apart (px)
MIN_LABEL_PX, MIN_MINOR_PX = 60.0, 6.0
TICK_HEIGHTS = (6, 4, 3, 2)         # labelled, half second, tenth of a second, frame


def label_step(px_per_s: float) -> float:
    """The spacing in seconds of the labelled ticks at *px_per_s*."""
    return next((s for s in LABEL_STEPS if s * px_per_s >= MIN_LABEL_PX), LABEL_STEPS[-1])


def fmt_tick(t: float, px_per_s: float) -> str:
    """The label of a tick, with as many decimals as the labelled spacing needs."""
    step = label_step(px_per_s)
    return f"{t:.{0 if step >= 1 else 1 if step >= 0.1 else 2}f}"


def frames_between(lookup, time_of, start: float, end: float, limit: int = 600) -> list[float]:
    """The times in [start, end] of the frames of one video. *lookup(t)* is the frame at a time (None where
    there is none), *time_of(frame)* the time of a frame; more than *limit* frames give none."""
    first, last = lookup(start), lookup(end)
    if first is None or last is None or last - first > limit:
        return []
    return [t for f in range(int(first), int(last) + 2) if start <= (t := time_of(f)) <= end]


def ruler_ticks(start: float, end: float, px_per_s: float, frame_times=None) -> list[tuple[float, int]]:
    """The ticks of a ruler over [start, end] seconds as (time, level): level 0 is labelled at a spacing that
    keeps the labels :data:`MIN_LABEL_PX` apart; zoomed in, ticks of 0.5 s (1) and 0.1 s (2) follow, and
    the frames (3, from *frame_times(start, end)*) once they are at least :data:`MIN_MINOR_PX` apart,
    each finer one only where a coarser one is not. :data:`TICK_HEIGHTS` are their heights."""
    if px_per_s <= 0 or end <= start:
        return []
    major = label_step(px_per_s)
    out: dict[int, tuple[float, int]] = {}
    for level, step in [(0, major)] + [(i + 1, s) for i, s in enumerate(MINOR_STEPS) if s < major]:
        if level and step * px_per_s < MIN_MINOR_PX:
            continue
        k = int(start // step)
        while (t := k * step) <= end:
            if t >= start:
                out.setdefault(round(t * 1000), (t, level))
            k += 1
    if frame_times is not None:
        times = frame_times(start, end)
        if len(times) > 1 and (times[-1] - times[0]) / (len(times) - 1) * px_per_s >= MIN_MINOR_PX:
            for t in times:
                out.setdefault(round(t * 1000), (t, 3))
    return sorted(out.values())
