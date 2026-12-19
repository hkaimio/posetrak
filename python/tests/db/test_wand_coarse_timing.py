# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Coarse timing level: a clock from the wand's code locks for a camera without a fine clock."""

from copy import deepcopy

import pytest

from posetrak.sync import from_wand_analysis
from posetrak.sync.from_wand_analysis import compile_wand_candidate, coarse_clock
from posetrak.sync.time_map import TimeMap
from posetrak.sync.values import SupportKind, SyncLoadError
from posetrak.sync.wand_clock_validation import binding
from posetrak.sync.wand_qualification import qualify_wand_candidate
from .wand_fixture import make_interval_bundle

ORDER = list(range(14))


def _lock(offset_s, start_s, *, agreement=1.0):
    return dict(locked=True, camera_rate=1.0, camera_offset_ms=1000 * (offset_s + start_s),
                agreement=agreement, margin=0.2, used_symbols=100, reason="confidence_pass")


def _coarse_domain(locks):
    """A domain without a fine clock whose training attempts locked at (start_s, offset_s, bank)."""
    banks, candidates = {}, []
    for start, offset, bank in locks:
        acquisition = _lock(offset, start)
        banks.setdefault(str(bank), dict(status="no_joined_fine_clock", attempts=[]))["attempts"].append(
            dict(start_s=start, end_s=start + 6.0, order=ORDER, coarse=acquisition))
        candidates.append(dict(bank=bank, physical_order=ORDER, response_window_s=[start, start + 6.0],
                               acquisition=acquisition, rate=1.0, offset_s=offset))
    domain = dict(pts_segment=0, status="coarse_only", clock=None, banks=banks,
                  coarse_candidates=candidates)
    video = dict(windows=[dict(pts_segment=0, start_s=s, end_s=s + 6.0, role="train")
                          for s in sorted({start for start, _, _ in locks})])
    return domain, video


def test_coarse_clock_is_the_median_of_locks_from_two_windows():
    domain, video = _coarse_domain([(0.0, 11.550, 1), (0.0, 11.553, 4), (30.0, 11.548, 4)])
    clock = coarse_clock(domain, video)
    assert clock["offset_s"] == pytest.approx(11.550)
    assert clock["spread_s"] == pytest.approx(0.005)
    assert clock["reference_pts_s"] == pytest.approx(10.0)


def test_coarse_clock_refuses_one_window_or_disagreeing_locks():
    assert coarse_clock(*_coarse_domain([(0.0, 11.550, 1), (0.0, 11.551, 4)])) is None
    assert coarse_clock(*_coarse_domain([(0.0, 11.550, 1), (30.0, 11.559, 1)])) is None


def test_unconfident_lock_does_not_count():
    domain, video = _coarse_domain([(0.0, 11.550, 1), (30.0, 11.551, 1)])
    for record in (domain["coarse_candidates"][1]["acquisition"],
                   domain["banks"]["1"]["attempts"][1]["coarse"]):
        record["agreement"] = 0.5
    assert coarse_clock(domain, video) is None


def _make_coarse(tmp_path, monkeypatch, held_out_error_s=0.0):
    """The interval bundle with its third camera timed by code locks only.

    The fixture has one training window, so one window is enough here; the two-window rule is
    tested on its own above.
    """
    monkeypatch.setattr(from_wand_analysis, "COARSE_MIN_WINDOWS", 1)
    c, q, r, args = make_interval_bundle(tmp_path)
    v = r["videos"][2]
    d = v["domains"][0]
    fine = d["clock"]
    train = next(w for w in v["windows"] if w["role"] == "train")
    acquisition = _lock(fine["offset_s"], train["start_s"])
    for bank in d["banks"].values():
        bank.update(status="no_joined_fine_clock",
                    attempts=[dict(start_s=train["start_s"], end_s=train["end_s"], order=ORDER,
                                   coarse=acquisition)])
        del bank["physical_order"]
    d.update(status="coarse_only", clock=None, candidate_clock=None,
             coarse_candidates=[dict(bank=1, physical_order=ORDER,
                                     response_window_s=[train["start_s"], train["end_s"]],
                                     acquisition=acquisition, rate=1.0, offset_s=fine["offset_s"])])
    v["status"] = "coarse_only"
    vid = v["video_id"]
    ev = args["evidence"][vid]
    ev["domain0_support_code"][:] = 0
    ev["domain0_reliable"][:] = False
    ev["domain0_shape_accepted"][:] = False
    d["evidence_ranges"] = [dict(first_frame=0, end_frame=100, pts_segment=0, reason="no_usable_phase")]
    d["quality"] = dict(observed_frames=0, contradiction_frames=0)
    validation = args.pop("clock_validation")
    manifest = validation["manifest"]
    manifest["refit_result"]["videos"][2] = deepcopy(v)
    validation["evidence"][vid] = deepcopy(ev)
    for check in manifest["domains"][vid]["0"]["coarse_checks"]:
        offset = fine["offset_s"] + (held_out_error_s if check["role"] == "validation" else 0.0)
        check["acquisition"] = _lock(offset, check["start_s"])
    c = compile_wand_candidate(q, r, **args, capture_id="capture")
    manifest["binding"] = binding(c, q, r, **args)
    args["clock_validation"] = validation
    return c, q, r, args


def test_coarse_camera_is_timed_with_its_stated_tolerance(tmp_path, monkeypatch):
    c, q, r, args = _make_coarse(tmp_path, monkeypatch)
    video = c["time_map"]["videos"]["v2"]
    assert [i["support_kind"] for i in video["intervals"]] == ["coarse"]
    assert video["models"][0]["rate"] == 1.0
    timeline = TimeMap(c["time_map"])
    estimate = timeline.time_for_frame(timeline.address("v2", 99))
    reference = video["intervals"][0]["tolerance_reference_pts_s"]
    assert estimate.support_kind == SupportKind.COARSE
    assert estimate.tolerance_s == pytest.approx(0.005 + 50e-6 * abs(9.9 - reference))
    fine = timeline.time_for_frame(timeline.address("v0", 50))
    assert fine.tolerance_s is None and "tolerance_s" not in fine.to_dict()


def test_coarse_support_needs_code_evidence_and_a_tolerance(tmp_path, monkeypatch):
    c, *_ = _make_coarse(tmp_path, monkeypatch)
    interval = c["time_map"]["videos"]["v2"]["intervals"][0]
    for change in (dict(evidence="optical_fine"), dict(tolerance_s=None)):
        document = deepcopy(c["time_map"])
        document["videos"]["v2"]["intervals"][0] = dict(interval, **change)
        with pytest.raises(SyncLoadError):
            TimeMap(document)


def test_coarse_camera_counts_towards_three_timed_cameras(tmp_path, monkeypatch):
    c, q, r, args = _make_coarse(tmp_path, monkeypatch)
    record = qualify_wand_candidate(c, q, r, **args)
    assert record["selectable"] and record["status"] == "partial"
    assert record["camera_levels"] == dict(camera0="fine", camera1="fine", camera2="coarse")
    assert "camera2:coarse_timing" in record["reasons"]
    assert record["cameras"]["camera2"]["coarse_frames"] == 100


def test_held_out_lock_off_the_coarse_clock_blocks_selection(tmp_path, monkeypatch):
    c, q, r, args = _make_coarse(tmp_path, monkeypatch, held_out_error_s=0.020)
    record = qualify_wand_candidate(c, q, r, **args)
    assert not record["selectable"]
    assert "camera2:domain0:coarse_held_out_contradiction" in record["reasons"]


def test_coarse_clock_without_validation_is_unchecked(tmp_path, monkeypatch):
    c, q, r, args = _make_coarse(tmp_path, monkeypatch)
    args.pop("clock_validation")
    record = qualify_wand_candidate(c, q, r, **args)
    assert not record["selectable"]
    assert any(reason.startswith("camera2:domain0:missing:") for reason in record["reasons"])
