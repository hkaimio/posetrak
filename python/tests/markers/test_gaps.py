# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The short-gap re-check of a tracklet (posetrak.markers.gaps)."""
from posetrak.markers.autolabel import TrackletScore, check_consistency
from posetrak.markers.gaps import find_gap_switch, gap_jumps


def dot(frames, x0=100.0, vx=2.0, y=50.0):
    return {f: (x0 + vx * f, y) for f in frames}


def test_continuation_across_a_gap_is_not_flagged():
    frames = dot([*range(0, 10), *range(14, 25)])
    assert [g.first_missing for g in gap_jumps(frames)] == [10]
    assert find_gap_switch(frames) is None


def test_jump_to_a_neighbour_across_a_gap_is_flagged():
    frames = {**dot(range(0, 10)), **{f: (x + 30, y) for f, (x, y) in dot(range(14, 25)).items()}}
    gap = find_gap_switch(frames)
    assert (gap.first_missing, gap.last_missing) == (10, 13) and gap.jump_px > 25


def test_gap_longer_than_the_limit_is_not_looked_at():
    frames = {**dot(range(0, 10)), **{f: (x + 30, y) for f, (x, y) in dot(range(50, 60)).items()}}
    assert find_gap_switch(frames, max_gap=30) is None
    assert find_gap_switch(frames, max_gap=60) is not None


def test_accelerating_dot_is_not_flagged():
    frames = {f: (100.0 + 0.1 * f * f, 50.0) for f in [*range(0, 10), *range(13, 23)]}
    assert find_gap_switch(frames, jump_px=15.0) is None


def test_gap_switch_is_a_check_reason_with_the_gap_as_stretch():
    jumped = {**dot(range(0, 10)), **{f: (x + 30, y) for f, (x, y) in dot(range(14, 25)).items()}}
    score = TrackletScore("c", 1, 0, 24, cost=__import__("numpy").array([2.0, 90.0]), slot=0, margin=88.0,
                          frames=jumped)
    score.gap = find_gap_switch(jumped)
    check_consistency([score], None, {}, None)
    assert score.check_reason == "gap_switch" and score.confidence == "review"
    assert score.switch_columns(["a", "b"]) == (10, 13, None)
