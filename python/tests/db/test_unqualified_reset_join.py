# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Plausible join point estimates are not qualified boundary evidence."""
from fractions import Fraction
import json
from pathlib import Path

import pytest

from posetrak.sync.recording import RecordingChapter, RecordingIndex, make_recording, native_ledger
from posetrak.sync.wire import make_ledger
from .chapter_boundary_fixture import evidence
from .test_recording_boundaries import compile


@pytest.fixture(scope="module")
def unqualified_reset():
    facts = json.loads((Path(__file__).resolve().parents[3] / "testdata/unqualified-reset-join-v1.json").read_text(encoding="utf-8"))
    chapters = []
    for i, count in enumerate(facts["frame_counts"]):
        ledger = make_ledger(str(i + 1) * 64, [dict(ordinal=n, pts=facts["first_pts"][i]+n*facts["pts_step"], time_base=facts["time_base"], pts_segment=0) for n in range(count)], decoder="fixture-presentation-v1")
        chapters.append(RecordingChapter(f"source{i}", native_ledger(ledger), 3840, 2160))
    return facts, make_recording("capture", "camera", chapters)


@pytest.mark.parametrize("point_index", [0, 1])
@pytest.mark.parametrize("kind,reason", [("none", "no_optical_evidence"), ("optical", "unknown_reference_or_epoch")])
def test_reset_join_without_qualified_producer_remains_unsupported(unqualified_reset, point_index, kind, reason):
    facts, recording = unqualified_reset
    index = RecordingIndex(recording)
    join = facts["frame_counts"][0]
    left = index.locate(index.address(join-1))
    right = index.locate(index.address(join))
    assert recording.frame_count == 195920
    assert left.local_ordinal == 145919 and left.pts == 146064919
    assert right.local_ordinal == 0 and right.pts == 0
    assert left.time_base == right.time_base == Fraction(1, 120000)
    for n in (join-1, join+1):
        a, b = index.locate(index.address(n-1)), index.locate(index.address(n))
        assert b.pts-a.pts == 1001
    assert facts["join_point_estimates_ms"][point_index] > facts["nominal_interval_ms"]
    assert facts["run_id"] is facts["emission_epoch"] is facts["endpoint_uncertainty"] is None
    assert not facts["producer_exists"]
    wire = evidence(recording, kind=kind)
    wire["uncertainty_kind"] = "unknown"
    wire["locks_qualified"] = False
    wire["cadence_verified"] = False
    for key in ("left_endpoint", "right_endpoint"):
        wire[key].update(interval_s=None, reference_key=None, emission_epoch_key=None)
    value, decision = compile(recording, wire)
    assert value.emission_epoch_key is value.reference_key is None
    assert decision.status == "unsupported" and decision.reason_code == reason
    assert decision.delta_lower is decision.delta_upper is None
    assert decision.missing_min is decision.missing_max is None
