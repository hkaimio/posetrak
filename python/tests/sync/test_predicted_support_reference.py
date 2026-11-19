# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Cross-check the wire-independent predicted timing contract against JSON goldens."""

import json
from pathlib import Path

import pytest

from posetrak.sync.predicted_support import (
    ConfigRefusal,
    EstimateReason,
    PairTimeEstimate,
    SupportKind,
    UncertaintyState,
    evaluate_frame,
    evaluate_pair_relative,
    resolve_source_frame_mapping,
)

DATA = Path(__file__).parents[1] / "data" / "predicted_time"
FRAME_GOLDEN = json.loads((DATA / "frame_time_golden.json").read_text(encoding="utf-8-sig"))
MAPPING_GOLDEN = json.loads((DATA / "source_mapping_golden.json").read_text(encoding="utf-8-sig"))
TIME_TOLERANCE_S = FRAME_GOLDEN["numeric_tolerance_seconds"]


def _enum_value(value):
    return value.value if value is not None else None


def _assert_frame(actual, expected):
    if "refusal_reason" in expected:
        assert isinstance(actual, ConfigRefusal)
        assert actual.reason.value == expected["refusal_reason"]
        return
    assert not isinstance(actual, ConfigRefusal)
    assert actual.time_s == pytest.approx(expected["time_s"], abs=TIME_TOLERANCE_S)
    assert actual.support_kind.value == expected["support_kind"]
    assert actual.nearest_anchor_distance_s == pytest.approx(expected["nearest_anchor_distance_s"], abs=TIME_TOLERANCE_S) if expected["nearest_anchor_distance_s"] is not None else actual.nearest_anchor_distance_s is None
    assert actual.bracketing_gap_s == pytest.approx(expected["bracketing_gap_s"], abs=TIME_TOLERANCE_S) if expected["bracketing_gap_s"] is not None else actual.bracketing_gap_s is None
    assert actual.tested_distance_limit_s == pytest.approx(expected["tested_distance_limit_s"], abs=TIME_TOLERANCE_S) if expected["tested_distance_limit_s"] is not None else actual.tested_distance_limit_s is None
    assert actual.tested_bracketing_gap_limit_s == pytest.approx(expected.get("tested_bracketing_gap_limit_s"), abs=TIME_TOLERANCE_S) if expected.get("tested_bracketing_gap_limit_s") is not None else actual.tested_bracketing_gap_limit_s is None
    assert _enum_value(actual.reason) == expected["reason"]
    assert _enum_value(actual.physical_uncertainty) == expected.get("physical_uncertainty", "unknown")
    assert _enum_value(actual.systematic_uncertainty) == expected.get("systematic_uncertainty", "unknown")


@pytest.mark.parametrize("case", FRAME_GOLDEN["frame_cases"], ids=lambda c: c["id"])
def test_frame_golden(case):
    _assert_frame(evaluate_frame(**case["input"]), case["expected"])


@pytest.mark.parametrize("case", FRAME_GOLDEN["pair_cases"], ids=lambda c: c["id"])
def test_pair_golden(case):
    a = evaluate_frame(**case["camera_a"])
    b = evaluate_frame(**case["camera_b"])
    result = evaluate_pair_relative(
        a, b,
        query_s=case["pair_query_s"],
        joint_anchor_times_s=case["joint_anchor_times_s"],
        max_joint_bracketing_gap_s=case["pair_max_joint_bracketing_gap_s"],
    )
    expected = case["expected"]
    if "refusal_reason" in expected:
        assert isinstance(result, ConfigRefusal)
        assert result.reason.value == expected["refusal_reason"]
        return
    assert isinstance(result, PairTimeEstimate)
    assert result.relative_offset_ms == pytest.approx(expected["relative_offset_ms"], abs=TIME_TOLERANCE_S * 1000)
    assert result.support_kind.value == expected["support_kind"]
    assert result.joint_anchor_distance_s == pytest.approx(expected["joint_anchor_distance_s"], abs=TIME_TOLERANCE_S) if expected["joint_anchor_distance_s"] is not None else result.joint_anchor_distance_s is None
    assert result.joint_bracketing_gap_s == pytest.approx(expected["joint_bracketing_gap_s"], abs=TIME_TOLERANCE_S) if expected["joint_bracketing_gap_s"] is not None else result.joint_bracketing_gap_s is None
    assert result.tested_joint_bracketing_gap_limit_s == pytest.approx(expected["tested_joint_bracketing_gap_limit_s"], abs=TIME_TOLERANCE_S) if expected["tested_joint_bracketing_gap_limit_s"] is not None else result.tested_joint_bracketing_gap_limit_s is None
    assert _enum_value(result.reason) == expected["reason"]


@pytest.mark.parametrize("case", MAPPING_GOLDEN["mapping_cases"], ids=lambda c: c["id"])
def test_source_mapping_golden(case):
    actual = resolve_source_frame_mapping(
        case["matches"], legacy_sequence=case["legacy_sequence"],
        build_time_available=case["build_time_available"],
    )
    expected = case["expected"]
    assert actual.usable is expected["usable"]
    assert actual.source_frame_id == expected["source_frame_id"]
    assert actual.use_build_time is expected["use_build_time"]
    assert _enum_value(actual.reason) == expected["reason"]


def _half_open_interval_index(timestamp_s, intervals):
    for index, (start_s, end_s) in enumerate(intervals):
        if start_s <= timestamp_s < end_s:
            return index
    return None


def test_run_retime_can_move_frame_to_another_filter_step():
    case = MAPPING_GOLDEN["filter_step_case"]
    assert _half_open_interval_index(case["stored_build_timestamp_s"], case["intervals_s"]) == case["expected_build_interval_index"]
    assert _half_open_interval_index(case["run_config_timestamp_s"], case["intervals_s"]) == case["expected_run_interval_index"]
    assert case["expected_build_interval_index"] != case["expected_run_interval_index"]


def test_fixture_uses_wire_independent_public_vocab():
    assert set(SupportKind) == {SupportKind.OBSERVED, SupportKind.PREDICTED, SupportKind.UNQUALIFIED}
    assert EstimateReason.SOURCE_MAPPING_AMBIGUOUS.value == "source_mapping_ambiguous"
    assert UncertaintyState.UNKNOWN.value == "unknown"
