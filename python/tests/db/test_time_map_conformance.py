# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Golden, source-independent fixtures shared with the native reader."""
from dataclasses import fields
import json
from pathlib import Path
import pytest
from posetrak.sync.time_map import FrameAddress, ImageLocation, TimeMap

FIXTURE = Path(__file__).resolve().parents[3] / "testdata" / "time-map-conformance.json"


def test_shared_time_map_cases():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    actual = []
    for case in data["cases"]:
        if case.get("expect_rejection"):
            with pytest.raises((ValueError, KeyError)):
                TimeMap(case["document"])
            actual.append({"rejected": True})
            continue
        timeline = TimeMap(case["document"])
        for query in case["queries"]:
            policy = query.get("policy", {})
            if query["kind"] == "frame":
                value = timeline.time_for_frame(FrameAddress(**query["address"]), policy=policy)
            elif query["kind"] == "observation":
                value = timeline.time_for_observation(FrameAddress(**query["address"]), ImageLocation(**query["location"]), policy=policy)
            else:
                reference = ImageLocation(**query["location"]) if query.get("location") else None
                value = timeline.frame_at_time(query["video_id"], query["time_s"], selection=query.get("selection", "nearest"), reference=reference, policy=policy)
            actual.append(value.to_dict())
    compare(data["expected"], actual)


def compare(expected, actual):
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            compare(expected[key], actual[key])
    elif isinstance(expected, list):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual):
            compare(left, right)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-12, rel=0)
    else:
        assert expected == actual
