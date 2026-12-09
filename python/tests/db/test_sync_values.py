# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Typed query values, parse precision and worker ownership regressions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass
import json

import pytest

from posetrak.sync.time_map import TimeMap, ImageLocation
from posetrak.sync.values import FrameAddress, Policy, ReasonCode, SyncLoadError, TimingUncertainty
from .test_time_maps import document


def assert_immutable(value):
    assert not isinstance(value, (dict, list, set, bytearray))
    if is_dataclass(value):
        assert value.__dataclass_params__.frozen
        for item in fields(value):
            assert_immutable(getattr(value, item.name))
    elif isinstance(value, tuple):
        for item in value:
            assert_immutable(item)


def test_parsed_values_and_results_are_deeply_immutable():
    data = document()
    data["videos"]["video"]["models"][0]["uncertainty"] = {
        "parameter_order": ["rate", "time_at_reference_s"],
        "parameter_units": ["s/s", "s"],
        "reference_pts_s": 0.0,
        "covariance": [[1e-8, 0.0], [0.0, 1e-6]],
        "systematic_status": "unknown",
    }
    timeline = TimeMap(data)
    estimate = timeline.time_for_frame(timeline.address("video", 10))
    assert_immutable(timeline.snapshot)
    assert_immutable(estimate)
    with pytest.raises(FrozenInstanceError):
        estimate.frame_address.ordinal = 20
    with pytest.raises(TypeError):
        estimate.uncertainty.covariance[0][0] = 2
    with pytest.raises(TypeError):
        timeline.videos["other"] = timeline.videos["video"]
    data["videos"]["video"]["ledger"]["frames"][10]["pts"] = 12345
    assert estimate.frame_address.pts == 100
    assert timeline.address("video", 10).pts == 100


@pytest.mark.parametrize("rate,offset", [(1.0, 1e16), (1e-320, 1.0)])
def test_unrepresentable_mapped_times_fail_during_parse(rate, offset):
    data = document()
    model = data["videos"]["video"]["models"][0]
    model.update(rate=rate, offset_s=offset)
    with pytest.raises(SyncLoadError) as caught:
        TimeMap(data)
    assert caught.value.code == "numeric_precision"
    assert caught.value.path == "$.videos.video.models.clock"


def test_structural_load_errors_are_typed():
    data = document()
    del data["videos"]["video"]["ledger"]
    with pytest.raises(SyncLoadError):
        TimeMap(data)
    with pytest.raises(SyncLoadError):
        TimeMap(None)
    data = document()
    data["videos"]["video"]["ledger"]["frames"][0]["ordinal"] = False
    # A corrupted identity is rejected regardless of how numeric comparison treats booleans.
    with pytest.raises(SyncLoadError):
        TimeMap(data)


def test_unknown_uncertainty_and_predicted_support_survive_query():
    timeline = TimeMap(document())
    estimate = timeline.time_for_frame(timeline.address("video", 70))
    assert estimate.usable and estimate.support_kind == "predicted"
    assert isinstance(estimate.uncertainty, TimingUncertainty)
    assert estimate.uncertainty.evaluated_clock_variance_s2 is None
    assert estimate.time_s is not None and estimate.candidate_time_s is None
    data = document()
    data["videos"]["video"]["intervals"][2].update(
        support_kind="unqualified", reason="producer-specific-gap"
    )
    result = TimeMap(data).time_for_frame(timeline.address("video", 70))
    assert result.reason.code == ReasonCode.OTHER_UNSUPPORTED
    assert result.to_dict()["reason"] == "producer-specific-gap"


def test_typed_query_and_metadata_paths_do_not_construct_json(monkeypatch):
    timeline = TimeMap(document())
    address = timeline.address("video", 10)

    def forbidden(*args, **kwargs):
        raise AssertionError("JSON used during typed query")

    monkeypatch.setattr(json, "loads", forbidden)
    monkeypatch.setattr(json, "dumps", forbidden)
    assert timeline.time_for_frame(address).usable
    assert not timeline.time_for_observation(address, ImageLocation(10, 20)).usable
    assert timeline.frame_at_time("video", -1.975).frame_address.ordinal == 10
    assert timeline.videos["video"].ledger.id == address.index_space_id
    assert isinstance(timeline.policy, Policy)


def test_boundary_round_trip_keeps_existing_wire_document():
    data = document()
    assert TimeMap(data).document == data


def test_inverse_cache_is_worker_owned_and_snapshot_can_be_rebound():
    timeline = TimeMap(document())

    def wrong_worker():
        with pytest.raises(RuntimeError, match="owning worker"):
            timeline.frame_at_time("video", -1.975)
        local = TimeMap.from_snapshot(timeline.snapshot)
        assert local.snapshot is timeline.snapshot
        return local.frame_at_time("video", -1.975)

    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(wrong_worker).result()
    assert result.frame_address.ordinal == 10
    assert not timeline._inverse_cache


def test_native_typed_query_section_has_no_wire_node_operations():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[3] / "cpp/src/core/time_map.cpp").read_text(
        encoding="utf-8"
    )
    query = source[source.index("VideoTiming const* TimeMap::video(") :]
    for forbidden in (
        "nlohmann::",
        "J::",
        "J(",
        "to_wire(",
        ".dump(",
        ".parse(",
        "policy_for(",
        "optional_wire(",
        ".document(",
    ):
        assert forbidden not in query, forbidden


@pytest.mark.parametrize(
    "change", ["negative_domain", "unsigned_overflow", "float_ordinal", "wrong_uncertainty_shape"]
)
def test_published_native_identity_ranges_are_validated(change):
    from posetrak.sync.identity import frame_ledger_id

    data = document()
    ledger = data["videos"]["video"]["ledger"]
    if change == "negative_domain":
        for row in ledger["frames"]:
            row["pts_segment"] = -1
        data["videos"]["video"]["intervals"] = [
            dict(first_frame=0, end_frame=100, support_kind="observed")
        ]
    elif change == "unsigned_overflow":
        ledger["frames"][0]["pts"] = 2**64 - 1
    elif change == "float_ordinal":
        ledger["frames"][0]["ordinal"] = 0.0
    else:
        data["videos"]["video"]["models"][0]["uncertainty"] = None
    ledger["id"] = frame_ledger_id(ledger)
    with pytest.raises(SyncLoadError):
        TimeMap(data)


def test_native_measurement_queries_stay_on_typed_path():
    from pathlib import Path

    source = Path(__file__).resolve().parents[3] / "cpp" / "src"
    db = (source / "db/session_reader.cpp").read_text(encoding="utf-8")
    clock = db[db.index("class ReaderTiming") : db.index("std::optional<SharedTimeWindow> window(")]
    bound = (source / "core/sync_job.cpp").read_text(encoding="utf-8")
    bound = bound[bound.index("FrameAddress BoundFrameClock::address(") :]
    loop = db[db.index("SessionReader::read_observations_impl(") :]
    # Binding and instance lookup are admission boundaries, not measurement code.
    loop = (
        loop[: loop.index("SessionReader::build_sync_job")]
        + loop[loop.index("SessionReader::read_unlabeled_candidates_impl") :]
    )
    for measurement_path in (clock, bound, loop):
        for wire_operation in ("Json::", "nlohmann::", ".dump(", ".document(", "to_wire("):
            assert wire_operation not in measurement_path, wire_operation

def test_ordinal_compatibility_methods_declare_bound_clock_replacement():
    from app.setup.db_context import SyncTable
    from posetrak.sync.table import PolicySyncTable
    for facade in (SyncTable, PolicySyncTable):
        for name in ("lookup", "frame_to_global_time"):
            assert "BoundFrameClock" in getattr(facade, name).__deprecated__
