# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Numeric validation production preserves inputs and temporal holdouts."""

from copy import deepcopy
import numpy as np
import pytest
from posetrak.analysis.wand_validation import compute_clock_validation
from posetrak.sync.wand_qualification import qualify_wand_candidate
from tests.db.wand_fixture import make_interval_bundle


def inputs(tmp_path):
    c, q, r, args = make_interval_bundle(tmp_path)
    traces = {
        vid: dict(
            ordinals=np.arange(100),
            domains=np.zeros(100, np.int64),
            times=np.arange(100) / 10,
            training=np.arange(100) < 60,
            bank_ids=np.array([1, 2]),
            available=np.ones((100, 2), bool),
            values=np.zeros((100, 2, 14, 3)),
            points=np.zeros((100, 2, 14, 2)),
        )
        for vid in args["sources"]
    }
    return c, q, r, args, traces


@pytest.mark.parametrize("margin,excluded", [(0.0, [15]), (0.25, [13, 14, 15, 16, 17])])
def test_producer_does_not_exclude_holdouts_or_mutate_source(
    tmp_path, monkeypatch, margin, excluded
):
    fitting = pytest.importorskip("sync_device.wand_fitting")
    coarse = pytest.importorskip("sync_device.coarse_code")
    c, q, r, args, traces = inputs(tmp_path)
    before = deepcopy(traces)
    captured = []
    original = args["clock_validation"]

    def refit(tr, dom, video, *unused):
        assert not tr["available"][15].any() and tr["available"][75].all()
        captured.append(np.flatnonzero(~tr["available"].any(1)).tolist())
        row = next(
            v
            for v in original["manifest"]["refit_result"]["videos"]
            if v["video_id"] == video.video_id
        )
        ev = {
            k.removeprefix("domain0_"): v.copy()
            for k, v in original["evidence"][video.video_id].items()
        }
        return deepcopy(row["domains"][0]), ev

    monkeypatch.setattr(fitting, "fit_domain", refit)
    monkeypatch.setattr(
        coarse,
        "acquire_cold",
        lambda *a: dict(locked=False, reason="insufficient_stable_frames"),
    )
    result = compute_clock_validation(
        c,
        q,
        r,
        sources=args["sources"],
        indexes=args["indexes"],
        evidence=args["evidence"],
        traces=traces,
        trace_file_sha256=original["trace_file_sha256"],
        training_exclusion_margin_s=margin,
    )
    assert captured == [excluded] * 3
    for vid in traces:
        assert (
            result["manifest"]["domains"][vid]["0"]["excluded_training_ordinals"]
            == excluded
        )
        for key in traces[vid]:
            np.testing.assert_array_equal(before[vid][key], traces[vid][key])


def test_unrecoverable_calibration_is_explicit_and_cannot_be_selected(
    tmp_path, monkeypatch
):
    fitting = pytest.importorskip("sync_device.wand_fitting")
    coarse = pytest.importorskip("sync_device.coarse_code")
    c, q, r, args, traces = inputs(tmp_path)

    def fail(*unused):
        raise ValueError("insufficient_row_clock_support")

    monkeypatch.setattr(fitting, "fit_domain", fail)
    monkeypatch.setattr(
        coarse,
        "acquire_cold",
        lambda *a: dict(locked=False, reason="insufficient_stable_frames"),
    )
    args["clock_validation"] = compute_clock_validation(
        c,
        q,
        r,
        sources=args["sources"],
        indexes=args["indexes"],
        evidence=args["evidence"],
        traces=traces,
        trace_file_sha256=args["clock_validation"]["trace_file_sha256"],
    )
    qualified = qualify_wand_candidate(c, q, r, **args)
    assert qualified["status"] == "needs-attention" and not qualified["selectable"]
    assert all(
        v["domains"][0]["classification"] == "insufficient_calibration"
        for v in qualified["cameras"].values()
    )
