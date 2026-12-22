# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Immutable support qualification and comparison-graph refusals."""

from copy import deepcopy
import pytest
from posetrak.sync.wand_qualification import qualify_wand_candidate
from posetrak.sync.from_analysis import fingerprint
from .wand_fixture import make_bundle


def test_connected_chain_is_ready_without_every_pair(tmp_path):
    c, q, r, args = make_bundle(tmp_path)
    before = deepcopy(c)
    record = qualify_wand_candidate(c, q, r, **args)
    assert (
        record["status"] == "ready"
        and c == before
        and c["admission"] == "diagnostic_only"
    )
    assert [p["comparison_edge"] for p in record["pairs"]] == [True, False, True]
    assert (
        record["uncertainty"]["covariance"] is None
        and record["uncertainty"]["physical_systematic"] is None
    )
    assert record["relative_reference"]["status"] == "image-derived-unverified"
    assert record["id"] == fingerprint({k: v for k, v in record.items() if k != "id"})
    for camera in record["cameras"].values():
        assert (
            camera["observed_frames"] + camera["predicted_frames"] + camera["unqualified_frames"]
            == camera["native_frames"]
        )
        assert (
            sum(camera["unsupported_reasons"].values()) == camera["unqualified_frames"]
        )


def test_contradictory_camera_cannot_be_ready(tmp_path):
    c, q, r, args = make_bundle(tmp_path, contradictory=True)
    record = qualify_wand_candidate(c, q, r, **args)
    assert record["status"] == "needs-attention"
    assert all(v["contradictory_frames"] == 1 for v in record["cameras"].values())


def test_rewritten_candidate_is_refused(tmp_path):
    c, q, r, args = make_bundle(tmp_path)
    c["time_map"]["videos"]["v0"]["models"][0]["offset_s"] += 0.001
    with pytest.raises(ValueError, match="differs"):
        qualify_wand_candidate(c, q, r, **args)


def test_changed_source_binding_is_refused(tmp_path):
    c, q, r, args = make_bundle(tmp_path)
    args["sources"]["v0"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        qualify_wand_candidate(c, q, r, **args)


@pytest.mark.parametrize("outcome", ["coarse_only", "ambiguous"])
def test_camera_without_timing_is_reported_not_fatal(tmp_path, outcome):
    from posetrak.sync.from_wand_analysis import compile_wand_candidate

    c, q, r, args = make_bundle(tmp_path)
    v = r["videos"][-1]
    d = v["domains"][0]
    v["status"] = d["status"] = outcome
    d["clock"] = None
    if outcome == "coarse_only":
        d["candidate_clock"] = None
    else:
        d["candidate_clock"]["response"]["optimizer_success"] = False
    c = compile_wand_candidate(q, r, **args, capture_id="capture")
    record = qualify_wand_candidate(c, q, r, **args)
    assert (
        record["status"] != "ready"
        and record["cameras"]["camera2"]["observed_frames"] == 0
    )
    assert record["camera_levels"]["camera2"] == "none"
    assert "camera2:none_timing" in record["reasons"]
    # The two others are enough to compare with each other.
    assert not [r for r in record["reasons"] if not r.startswith("camera2:")]
    assert record["status"] == "partial"


def test_disconnected_comparison_graph_needs_attention(tmp_path):
    c, q, r, args = make_bundle(tmp_path, disconnected=True)
    record = qualify_wand_candidate(c, q, r, **args)
    assert record["status"] == "needs-attention" and not record["connected_comparison_graph"]
    assert "held_out_comparison_graph_disconnected" in record["reasons"]


@pytest.mark.parametrize("count,status,reasons", [
    (2, "ready", []),
    (1, "needs-attention", ["at_least_two_requested_cameras_required"]),
])
def test_two_cameras_that_agree_are_ready_and_one_is_not(tmp_path, count, status, reasons):
    from posetrak.sync.from_wand_analysis import compile_wand_candidate

    c, q, r, args = make_bundle(tmp_path)
    q["videos"] = q["videos"][:count]
    r["videos"] = r["videos"][:count]
    for mapping in args.values():
        for i in range(count, 3):
            mapping.pop(f"v{i}")
    r["request_sha256"] = fingerprint(q)
    c = compile_wand_candidate(q, r, **args, capture_id="capture")
    record = qualify_wand_candidate(c, q, r, **args)
    assert record["status"] == status, record["reasons"]
    assert set(reasons) <= set(record["reasons"])


def test_overlapping_domain_spans_are_ambiguous_not_common_support():
    from posetrak.sync.wand_qualification import _overlapping_spans

    assert _overlapping_spans([[2.0, 6.0], [4.0, 8.0]])
    assert _overlapping_spans([[2.0, 6.0], [6.0, 8.0]])
    assert not _overlapping_spans([[2.0, 6.0], [6.1, 8.0]])


@pytest.mark.parametrize("found,capture,camera", [
    (dict(displaced=True, shift=1), True, False),
    (dict(displaced=False, shift=None), False, True),
])
def test_a_camera_that_sees_the_beacon_but_not_its_code_says_why(tmp_path, found, capture, camera):
    from posetrak.sync.qualification_text import advice
    from posetrak.sync.from_wand_analysis import compile_wand_candidate

    c, q, r, args = make_bundle(tmp_path)
    v = r["videos"][-1]
    v["status"] = v["domains"][0]["status"] = "coarse_only"
    v["domains"][0].update(clock=None, candidate_clock=None)
    plain = qualify_wand_candidate(compile_wand_candidate(q, r, **args, capture_id="capture"), q, r, **args)
    assert not {"leds_not_at_survey", "camera2:code_not_read"} & set(plain["reasons"])
    v["led_check"] = {"3": dict(found, lights=14, at_places=3, between=9, pictures=20)}
    c = compile_wand_candidate(q, r, **args, capture_id="capture")
    record = qualify_wand_candidate(c, q, r, **args)
    assert ("leds_not_at_survey" in record["reasons"]) is capture
    assert ("camera2:code_not_read" in record["reasons"]) is camera
    assert record["status"] == plain["status"] == "partial"
    said = advice(record["reasons"], dict(camera2="gopro 3"))
    assert ("survey the beacon again" in said) is capture and ("gopro 3 saw the beacon" in said) is camera


def test_a_timing_says_that_its_target_was_accepted_over_the_normal_limit(tmp_path):
    from posetrak.sync.qualification_text import ACCEPTED_SURVEY
    from posetrak.sync.from_wand_analysis import compile_wand_candidate

    c, q, r, args = make_bundle(tmp_path)
    plain = qualify_wand_candidate(c, q, r, **args)
    assert "target_note" not in plain
    q["target"]["provenance"] = r["target"]["provenance"] = f"walk; {ACCEPTED_SURVEY} 0.25: bank 1 0.27; cameras a, b"
    r["target_sha256"] = fingerprint(r["target"])
    r["request_sha256"] = fingerprint(q)
    record = qualify_wand_candidate(compile_wand_candidate(q, r, **args, capture_id="capture"), q, r, **args)
    assert record["status"] == plain["status"] and record["reasons"] == plain["reasons"]
    assert record["target_note"] == f"{ACCEPTED_SURVEY} 0.25: bank 1 0.27."
