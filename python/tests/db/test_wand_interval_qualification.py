# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Local exclusions cannot weaken clock/epoch, graph or native-frame support checks."""

from copy import deepcopy
import sys
import numpy as np
import pytest
from posetrak.sync.wand_qualification import qualify_wand_candidate
from posetrak.sync.from_wand_analysis import compile_wand_candidate
from posetrak.sync.time_map import TimeMap
from posetrak.sync.values import SupportKind
from posetrak.sync.wand_clock_validation import (
    binding,
    fitting_exclusions,
    METHOD,
    NEIGHBORHOOD_METHOD,
)
from .wand_fixture import make_interval_bundle


def test_local_rejections_are_partial_with_exact_original_support(
    tmp_path, monkeypatch
):
    c, q, r, args = make_interval_bundle(tmp_path)
    before = deepcopy(c)
    monkeypatch.setitem(sys.modules, "sync_device", None)
    record = qualify_wand_candidate(c, q, r, **args)
    assert record["status"] == "partial" and record["selectable"] is True
    assert c == before
    assert all(
        v["domains"][0]["classification"] == "local_rejection"
        for v in record["cameras"].values()
    )
    assert all(row["longest_span_s"] > 0 for row in record["common_usable_spans"])
    clock = TimeMap(c["time_map"])
    for vid, v in c["time_map"]["videos"].items():
        excluded = [
            row for row in record["excluded_intervals"] if row["video_id"] == vid
        ]
        for n in range(len(v["ledger"]["frames"])):
            estimate = clock.time_for_frame(clock.address(vid, n))
            assert estimate.usable
            if any(row["first_frame"] <= n < row["end_frame"] for row in excluded):
                assert estimate.support_kind in {SupportKind.UNQUALIFIED, SupportKind.PREDICTED}
        assert clock.time_for_frame(clock.address(vid, 15)).support_kind == SupportKind.UNQUALIFIED
        assert clock.time_for_frame(clock.address(vid, 75)).support_kind == SupportKind.UNQUALIFIED


def test_missing_removal_evidence_remains_attention(tmp_path):
    c, q, r, args = make_interval_bundle(tmp_path)
    args.pop("clock_validation")
    record = qualify_wand_candidate(c, q, r, **args)
    assert record["status"] == "needs-attention" and not record["selectable"]
    assert any(
        "missing:clock-validation.json" in reason for reason in record["reasons"]
    )


@pytest.mark.parametrize("kind", ["epoch", "unstable", "coarse-only", "insufficient"])
def test_contradictory_domain_is_not_selectable_and_an_untimed_camera_is_left_out(tmp_path, kind):
    c, q, r, args = make_interval_bundle(tmp_path)
    proof = args["clock_validation"]["manifest"]
    if kind == "epoch":
        proof["domains"]["v2"]["0"]["coarse_checks"][0]["acquisition"][
            "camera_offset_ms"
        ] += 32
    elif kind == "unstable":
        v = proof["refit_result"]["videos"][-1]
        d = v["domains"][0]
        d["status"] = v["status"] = "ambiguous"
        d["clock"] = None
        d["candidate_clock"]["offset_s"] += 0.0216
        d["candidate_clock"]["response"]["offset_ms"] += 21.6
    elif kind == "insufficient":
        v = proof["refit_result"]["videos"][-1]
        d = v["domains"][0]
        d["status"] = v["status"] = "not_found"
        d["clock"] = d["candidate_clock"] = None
    else:
        v = r["videos"][-1]
        d = v["domains"][0]
        d["status"] = v["status"] = "coarse_only"
        d["clock"] = d["candidate_clock"] = None
        c = compile_wand_candidate(
            q,
            r,
            sources=args["sources"],
            indexes=args["indexes"],
            evidence=args["evidence"],
            capture_id="capture",
        )
        proof["binding"] = binding(
            c,
            q,
            r,
            sources=args["sources"],
            indexes=args["indexes"],
            evidence=args["evidence"],
        )
        proof["domains"]["v2"]["0"]["coarse_checks"] = []
    result = qualify_wand_candidate(c, q, r, **args)
    if kind == "coarse-only":  # no evidence at all: the camera has no timing, and the two others agree
        assert result["camera_levels"]["camera2"] == "none"
        assert result["cameras"]["camera2"]["observed_frames"] == 0
        assert result["status"] == "partial"
        return
    assert result["status"] == "needs-attention" and not result["selectable"]
    if kind == "unstable":
        assert (
            "unstable_recalibration"
            in result["cameras"]["camera2"]["domains"][0]["reasons"]
        )
    assert (
        result["cameras"]["camera2"]["domains"][0]["classification"]
        != "local_rejection"
    )


@pytest.mark.parametrize("change", ["mask", "role", "trace", "binding", "version"])
def test_changed_validation_provenance_refuses(tmp_path, change):
    c, q, r, args = make_interval_bundle(tmp_path)
    proof = args["clock_validation"]
    if change == "mask":
        proof["manifest"]["domains"]["v2"]["0"]["excluded_training_ordinals"] = []
    elif change == "role":
        proof["evidence"]["v2"]["domain0_training"][75] = True
    elif change == "trace":
        proof["trace_file_sha256"]["v2"] = "b" * 64
    elif change == "binding":
        proof["manifest"]["binding"]["candidate_sha256"] = "b" * 64
    else:
        proof["manifest"]["schema"] = "future"
    with pytest.raises(ValueError):
        qualify_wand_candidate(c, q, r, **args)


def test_neighborhood_exclusion_uses_time_without_touching_holdouts():
    e = dict(
        p_training=np.array([True, True, False, True]),
        p_support_code=np.array([1, 2, 1, 1]),
        p_times=np.array([0.0, 1.0, 1.1, 1.2]),
    )
    assert fitting_exclusions(e, "p_", METHOD).tolist() == [False, True, False, False]
    assert fitting_exclusions(e, "p_", NEIGHBORHOOD_METHOD).tolist() == [
        False,
        True,
        False,
        True,
    ]


def test_refit_cannot_hide_loss_of_the_held_out_comparison_graph(tmp_path):
    from .wand_fixture import update_domain_evidence

    c, q, r, args = make_interval_bundle(tmp_path)
    proof = args["clock_validation"]
    ev = proof["evidence"]["v2"]
    held = ~ev["domain0_training"]
    ev["domain0_phase_residual_ms"][held] = [1.1, -1.1]
    ev["domain0_shape_accepted"][held] = True
    ev["domain0_reliable"][held] = False
    ev["domain0_support_code"][held] = 2
    d = proof["manifest"]["refit_result"]["videos"][-1]["domains"][0]
    update_domain_evidence(d, ev)
    d["validation"].update(
        raw_abs_residual_p50_p95_ms=[0.0, 0.0],
        raw_over_1ms_frames=0,
        bank_contradiction_frames=40,
    )
    record = qualify_wand_candidate(c, q, r, **args)
    assert record["connected_comparison_graph"] is True
    assert record["refit_connected_comparison_graph"] is False
    assert record["status"] == "needs-attention" and not record["selectable"]
    assert "held_out_refit_comparison_graph_disconnected" in record["reasons"]
