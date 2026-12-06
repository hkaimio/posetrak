# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""gaps.py — does a tracklet still follow the same dot after a short gap?

The tracklet linker bridges a few frames in which its dot is not found. When a second dot
lies close by, the dot found after the gap may be that neighbour: the tracklet changes
identity at the gap. The per-frame switch test (:func:`posetrak.markers.autolabel.find_switches`)
sees such a change only once the dots differ in their distance from a *different slot*; the
test here needs no slots. It compares the dot before and after each short gap with where the
motion before and after the gap says the dot should be, and reports gaps it does not reach.

The result is a flag for a person to look at, never a change of an assignment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GAP_FRAMES = 30          # longest gap (missing frames) that is re-checked
JUMP_PX = 20.0           # a dot this far from the extrapolation across the gap (distorted pixels, 4K footage)
VELOCITY_FRAMES = 5      # frames each side of a gap that give the dot's velocity there


@dataclass(frozen=True)
class Gap:
    first_missing: int       # first frame without the dot
    last_missing: int        # last frame without the dot
    jump_px: float           # how far the dot after the gap is from where the motion puts it


def gap_jumps(frames: dict[int, tuple[float, float]], max_gap: int = GAP_FRAMES) -> list[Gap]:
    """Every gap of at most *max_gap* missing frames in a tracklet (``{frame: (x, y)}``), with its jump.

    The jump is the smaller of two misses: the dot after the gap against the motion before it
    carried forward, and the dot before the gap against the motion after it carried back. A
    dot that merely accelerates across the gap misses one of them by little; a change of dot
    misses both.
    """
    order = sorted(frames)
    pts = np.array([frames[f] for f in order], float)
    out = []
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        if not 1 < b - a <= max_gap + 1:
            continue
        before = _velocity(order, pts, max(0, i - VELOCITY_FRAMES), i)
        after = _velocity(order, pts, i + 1, min(len(order) - 1, i + 1 + VELOCITY_FRAMES))
        d = pts[i + 1] - pts[i]
        miss = [np.hypot(*(d - v * (b - a))) for v in (before, after)]
        out.append(Gap(a + 1, b - 1, float(min(miss))))
    return out


def _velocity(order: list[int], pts: np.ndarray, i: int, j: int) -> np.ndarray:
    """Pixels per frame between samples *i* and *j* (zero for a single sample)."""
    return (pts[j] - pts[i]) / (order[j] - order[i]) if j > i else np.zeros(2)


def find_gap_switch(frames: dict[int, tuple[float, float]], max_gap: int = GAP_FRAMES,
                    jump_px: float = JUMP_PX) -> Gap | None:
    """The gap of the tracklet whose jump is largest and over *jump_px*, or None."""
    over = [g for g in gap_jumps(frames, max_gap) if g.jump_px > jump_px]
    return max(over, key=lambda g: g.jump_px, default=None)
