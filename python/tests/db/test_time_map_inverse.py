# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The shortcuts of time-map evaluation answer as the per-frame evaluation does."""
from fractions import Fraction

import pytest

from posetrak.sync.time_map import TimeMap
from posetrak.sync.values import NativeFrame, time_base_fraction
from tests.db.test_time_maps import document


def test_frame_seconds_are_the_rounded_exact_time():
    for pts, base in ((3003, "1001/30000"), (2**62 + 1, "1/90000"), (-7, "1/3")):
        row = NativeFrame(0, pts, base, 0)
        assert row.exact_seconds == pts * Fraction(base)
        assert row.seconds == float(pts * Fraction(base))
    with pytest.raises(ValueError):
        time_base_fraction("abc")


@pytest.mark.parametrize("selection", ["nearest", "at_or_before"])
def test_inverse_returns_the_forward_estimate_of_the_chosen_frame(selection):
    timeline = TimeMap(document())
    ordinals = [*range(40), *range(60, 100)]  # the frames inside a support interval
    for ordinal in ordinals:
        forward = timeline.time_for_frame(timeline.address("video", ordinal))
        found = timeline.frame_at_time("video", forward.time_s, selection=selection)
        assert found.frame_address.ordinal == ordinal
        assert found.to_dict() == dict(forward.to_dict(), selection_offset_s=0.0)


@pytest.mark.parametrize("row", [{"time_base": "0/1"}, {"pts": 40}, {"time_base": "1/10000"}])
def test_pts_must_still_increase_across_time_bases(row):
    data = document()
    ledger = data["videos"]["video"]["ledger"]
    ledger["frames"][5].update(row)
    from posetrak.sync.identity import frame_ledger_id
    ledger["id"] = frame_ledger_id(ledger)
    with pytest.raises(ValueError, match="time base" if row.get("time_base") == "0/1" else "Non-increasing"):
        TimeMap(data)
