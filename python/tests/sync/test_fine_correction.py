# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The correction of a clock between blocks that were read again."""

import numpy as np
import pytest

from posetrak.sync.fine_correction import correct, step_words

FRAME_MS = 1000 / 120
TIMES = np.arange(120 * 60) * FRAME_MS + 1000  # a video of one minute, from 1 s on the beacon's clock


def piece(n, correction, first=0, end=240, **values):
    start = n * 240 - 120
    return dict(dict(first_frame=start + first, end_frame=start + end, correction_ms=correction,
                     clock_ms=n * 2000 + (first + end) / 2 * FRAME_MS, phase_ms=None, agreement=1.0, spread_ms=0.2,
                     tail_ms=0.3, readings=end - first, symbols=60), **values)


def corrected(blocks):
    """``(correction of every frame, the Correction)``."""
    result = correct(TIMES, blocks, lambda numbers: pytest.fail("no readings are needed"))
    out = np.zeros(len(TIMES))
    for first, end, slope, constant in result.spans:
        out[first:end] = slope * TIMES[first:end] + constant
    return out, result


def at(values, second):
    return float(np.interp(second * 1000, TIMES, values))


def test_the_correction_is_linear_between_blocks_and_fades_out_beside_them():
    values, _ = corrected({n: [piece(n, c)] for n, c in ((5, 0.2), (6, 0.4), (7, 0.3))})
    assert at(values, 11) == pytest.approx(0.2, abs=0.01) and at(values, 12) == pytest.approx(0.3, abs=0.01)
    assert at(values, 14) == pytest.approx(0.35, abs=0.01)
    assert at(values, 10) == pytest.approx(0.1, abs=0.01) and at(values, 8.9) == 0 and at(values, 17.1) == 0


def test_what_is_read_beside_a_range_does_not_change_it():
    few = {n: [piece(n, 0.05 * n)] for n in (5, 6, 7, 8)}
    before, _ = corrected(few)
    after, _ = corrected({**few, **{n: [piece(n, -0.1)] for n in (3, 4, 9, 10)}})
    inside = (TIMES >= 12000) & (TIMES < 16000)
    np.testing.assert_allclose(before[inside], after[inside], atol=1e-9)
    assert not np.allclose(before, after)


def test_blocks_without_readings_take_what_is_between_their_neighbours():
    values, _ = corrected({5: [piece(5, 0.2)], 6: [], 7: [], 8: [piece(8, 0.8)]})
    assert at(values, 14) == pytest.approx(0.5, abs=0.01)


def test_the_first_and_the_last_block_of_a_video_need_no_neighbour():
    values, _ = corrected({0: [piece(0, 0.5, 120)], 1: [piece(1, 0.5)]})
    assert values[0] == pytest.approx(0.5)
    values, _ = corrected({29: [piece(29, 0.5)], 30: [piece(30, 0.5, 0, 120)]})
    assert values[-1] == pytest.approx(0.5)


def test_uneven_and_contradicting_blocks_correct_nothing():
    values, result = corrected({5: [piece(5, 0.9, spread_ms=1.8)],
                                6: [piece(6, None, phase_ms=0.1, agreement=0.6)], 7: []})
    assert not values.any() and result.uneven == {5: 1.8} and result.contradicting == {6}
    # A few stray readings of a hidden beacon are not uneven frame times.
    assert not corrected({5: [piece(5, 0.9, spread_ms=1.8, readings=40)]})[1].uneven


def test_a_piece_too_short_for_its_round_takes_that_of_its_neighbour():
    short = dict(phase_ms=0.4, agreement=None, symbols=10)
    values, result = corrected({5: [piece(5, 24.5)], 6: [piece(6, None, **short)]})
    assert at(values, 13) == pytest.approx(24.4) and not result.jumps
    assert at(corrected({6: [piece(6, None, **short)]})[0], 13) == pytest.approx(0.4)
    assert not corrected({6: [piece(6, None, **dict(short, phase_ms=4))]})[0].any()


@pytest.mark.parametrize("frames, words", [(1, "1 lost frame"), (-2, "2 doubled frames")])
def test_a_jump_stays_a_jump_and_time_never_runs_backwards(frames, words):
    fine = pytest.importorskip("sync_device.wand_fine")
    from sync_device.sequence import bits

    step, change = frames * FRAME_MS, 13123.0
    true = TIMES + np.where(TIMES >= change, step, 0)
    values = dict(phase_ms=true % 12, code=bits()[(true // 32).astype(int)] * 2.0 - 1, weight=np.ones(len(true)))

    def readings(numbers):
        inside = np.isin(TIMES // 2000, numbers)
        return TIMES[inside], np.flatnonzero(inside), {k: v[inside] for k, v in values.items()}

    blocks = {}
    for n in range(4, 9):
        clock, ordinals, own = readings([n])
        blocks[n] = fine.block_pieces(clock, dict(own, ordinals=ordinals))
    result = correct(TIMES, blocks, readings)
    out = TIMES.copy()
    for first, end, slope, constant in result.spans:
        out[first:end] += slope * TIMES[first:end] + constant
    assert (np.diff(out) > 0).all()
    [jump] = result.jumps
    assert jump["time_ms"] == pytest.approx(change, abs=2 * FRAME_MS) and jump["uncertain"] is None
    assert step_words(jump["step_ms"], FRAME_MS) == words
    away = (TIMES > 10000) & (TIMES < 16000) & (abs(TIMES - change) > 40)
    np.testing.assert_allclose(out[away], true[away], atol=0.05)
