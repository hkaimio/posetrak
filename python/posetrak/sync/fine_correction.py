# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""How a camera's clock is corrected where its frames were compared with the beacon again.

The frames are read in blocks of :data:`BLOCK_S` on the beacon's clock, the same blocks for every camera and
range. A block has one level, by how much the clock is off there, or two when the level jumps inside it
(``sync_device.wand_fine.block_pieces``). Between the middles of the levels the correction changes linearly;
a jump stays a jump. The first and the last block of a run of blocks only support those between them, so what
is measured beside a run later does not change the times inside it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BLOCK_S = 2.0
SAME_MS = 1.0  # levels closer than this are one clock that changes slowly; further apart, a jump
UNEVEN_MS = 1.0  # spread of the readings above which the frame times are uneven; .3 ms is usual
OUTSIDE_S = 2.0  # over this time beside a run the correction fades out
PLACED_FRAMES = 3  # a jump narrowed down to this many frames is placed exactly enough
RING_MS = 12.0  # the fine LEDs repeat after this time
FULL_SEARCH_SYMBOLS = 24  # slow-code symbols from which a missing round means that code and LEDs do not agree


@dataclass
class Correction:
    """The correction of one camera."""

    # (first frame, end frame, slope, constant in ms): added to the clock is slope * time_ms + constant
    spans: list = field(default_factory=list)
    # dicts of time_ms, step_ms, and uncertain: the (first, end) frames that it may lie in, None if narrowed down
    jumps: list = field(default_factory=list)
    levels: list = field(default_factory=list)  # time_ms of each level used
    uneven: dict = field(default_factory=dict)  # block -> spread of its readings, ms
    contradicting: set = field(default_factory=set)  # blocks whose slow code and fine LEDs do not agree


def block_of(time_ms):
    """The number of the block of a time on the beacon's clock, in ms; also of an array of times."""
    return np.floor(np.asarray(time_ms) / (BLOCK_S * 1000)).astype(np.int64)


def read_runs(times_ms, blocks):
    """The runs of consecutive blocks that were read, each as a list of numbers.

    A block beside them that lies before the video or after it has nothing to read and counts as read.
    """
    beyond = {int(block_of(times_ms[0])) - 1, int(block_of(times_ms[-1])) + 1}
    out = []
    for n in sorted({*blocks, *(n for n in beyond if n - 1 in blocks or n + 1 in blocks)}):
        if out and n == out[-1][-1] + 1:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _nearest_round(piece, others):
    """The correction of a piece whose slow code is too short to tell the round, by the pieces beside it."""
    for other in others:
        if other["correction_ms"] is not None:
            off = (piece["phase_ms"] - other["correction_ms"] + RING_MS / 2) % RING_MS - RING_MS / 2
            if abs(off) <= SAME_MS:
                return other["correction_ms"] + off
    if piece["agreement"] is None and abs(piece["phase_ms"]) <= SAME_MS:
        return piece["phase_ms"]  # nothing says that it is another round than the clock's
    return None


def correct(times_ms, blocks, readings):
    """The correction of a camera's clock from the blocks that were read.

    Args:
        times_ms: The time of each frame by its clock, on the beacon's clock, increasing.
        blocks: Block number -> its pieces. A block without readings has none.
        readings: Called with a list of block numbers; returns the times of their frames, the frames'
            ordinals and the readings, as :func:`sync_device.wand_fine.jump_between` takes them.

    Returns:
        The ``Correction``.
    """
    result = Correction()
    knots = []  # (time_ms, correction_ms), the correction linear between them
    for run in read_runs(times_ms, blocks):
        levels = _levels(run, blocks, result)
        if levels:
            part = _run_knots(run, levels, times_ms, readings, result)
            if knots and knots[-1][0] >= part[0][0]:  # no room to fade out and in again
                knots.pop()
                part.pop(0)
            knots += part
    for (t0, c0), (t1, c1) in zip(knots, knots[1:]):
        first, end = np.searchsorted(times_ms, [t0, t1])
        if end > first and (c0 or c1):
            slope = (c1 - c0) / (t1 - t0)
            if slope <= -1:
                raise ValueError("The beacon's readings would let the camera's time run backwards")
            result.spans.append((int(first), int(end), slope, c0 - slope * t0))
    return result


def _levels(run, blocks, result):
    """The levels of a run that can be used, as pieces with their ``correction_ms`` and block ``n``."""
    pieces = [dict(p, n=n) for n in run for p in blocks.get(n, ())]
    pieces = [p for p in pieces if p["spread_ms"] <= UNEVEN_MS or _note_uneven(p, result)]
    levels = []
    for i, p in enumerate(pieces):
        c = p["correction_ms"]
        if c is None and p["symbols"] < FULL_SEARCH_SYMBOLS:
            c = _nearest_round(p, [*reversed(pieces[:i]), *pieces[i + 1:]])
        elif c is None:
            result.contradicting.add(p["n"])
        if c is not None:
            levels.append(dict(p, correction_ms=c))
    result.levels += [p["clock_ms"] for p in levels]
    return levels


def _note_uneven(piece, result):
    """Note a piece with uneven frame times; a few stray readings of a hidden beacon are not one."""
    if piece["readings"] >= (piece["end_frame"] - piece["first_frame"]) / 2:
        result.uneven[piece["n"]] = piece["spread_ms"]
    return False


def _run_knots(run, levels, times_ms, readings, result):
    """The knots of one run of blocks: from no correction through its levels to none again."""
    start, end = (run[0] + 1) * BLOCK_S * 1000, run[-1] * BLOCK_S * 1000
    first, last = levels[0], levels[-1]
    knots = [(first["clock_ms"], first["correction_ms"])]
    for a, b in zip(levels, levels[1:]):
        step = b["correction_ms"] - a["correction_ms"]
        if abs(step) > SAME_MS:
            _jump(a, b, step, times_ms, readings, knots, result)
        knots.append((b["clock_ms"], b["correction_ms"]))
    head, tail = min(first["clock_ms"], start), max(last["clock_ms"], end)
    fade = [max(OUTSIDE_S * 1000, 2 * abs(p["correction_ms"])) for p in (first, last)]
    return [(head - fade[0], 0.0), (head, first["correction_ms"]), *knots,
            (tail, last["correction_ms"]), (tail + fade[1], 0.0)]


def _jump(a, b, step, times_ms, readings, knots, result):
    """Add the jump between two levels to *knots* and to the notes of *result*."""
    from sync_device.wand_fine import jump_between

    clock, ordinals, values = readings(list(range(a["n"], b["n"] + 1)))
    inside = (ordinals >= a["first_frame"]) & (ordinals < b["end_frame"])
    low, high = jump_between(clock[inside], {k: v[inside] for k, v in values.items()},
                             a["correction_ms"], b["correction_ms"])
    ordinals = ordinals[inside]
    low, high = (int(ordinals[min(i, len(ordinals) - 1)]) for i in (low, high))
    at = float(times_ms[(low + high) // 2])
    # Time must not run backwards where a frame is there twice, so a step back is spread over the frames before it.
    before = at - 2 * max(0.0, -step)
    knots += [(max(before, knots[-1][0]), a["correction_ms"]), (at, b["correction_ms"])]
    result.jumps.append(dict(time_ms=at, step_ms=step,
                             uncertain=(low, high) if high - low > PLACED_FRAMES else None))


def step_words(step_ms, frame_ms):
    """What a jump of the clock means: lost or doubled frames when it is a whole number of them."""
    frames = round(step_ms / frame_ms)
    if frames and abs(step_ms - frames * frame_ms) <= 0.5:
        n = abs(frames)
        return f"{n} {'lost' if frames > 0 else 'doubled'} frame{'' if n == 1 else 's'}"
    return f"a clock step of {step_ms:+.1f} ms"
