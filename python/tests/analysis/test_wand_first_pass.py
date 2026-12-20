# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A stored first pass must change what is decoded and nothing else."""
from copy import deepcopy
import os
import shutil

import numpy as np
import pytest

from posetrak.analysis import wand_capture
from posetrak.analysis.decoder_configuration import DecoderConfiguration
from posetrak.analysis.reusable_wand import (NativeWandFrames, NativeWandMarkers,
                                             analyze_reusable_wand_video)

from test_wand_capture import capture, moving_coded_video, run  # noqa: F401

FRAMES = 1080
OPTIONS = dict(training_windows=1, validation_windows=1)
# A short selected pass, for the tests that are about the store itself.
SHORT = [dict(pts_segment=0, first_frame=60, end_frame=180)]


@pytest.fixture(scope="module")
def moving(tmp_path_factory):
    pytest.importorskip("sync_device.wand_decoder")
    path = tmp_path_factory.mktemp("wand") / "moving.mkv"
    target, camera = moving_coded_video(path)
    video = dict(video_id="v", camera_id="camera", camera_model=camera.to_dict(),
                 source_sha256=wand_capture.source_hash(path))
    return path, video, target.to_dict()


def analyze(moving, store=None, *, options=OPTIONS, ranges=None, cancelled=lambda: False):
    path, video, target = moving
    if ranges is not None:
        video = dict(video, refinement_native_ranges=ranges)
    frames = NativeWandFrames({"v": path}, decoder_config=DecoderConfiguration("FRAME", 1, 1, 2))
    markers = NativeWandMarkers(target["dictionary"], "v", video["source_sha256"])
    messages = []

    def progress(event):
        if event["stage"] == "first_pass":
            messages.append(event["message"])

    analysis = analyze_reusable_wand_video(video, target, frames, markers, options=options,
                                           progress=progress, cancelled=cancelled,
                                           first_pass_dir=store)
    return analysis, frames.metrics, markers, messages


def assert_same(first, second):
    assert first.native_index == second.native_index
    for name in ("traces", "evidence"):
        a, b = getattr(first, name), getattr(second, name)
        assert a.keys() == b.keys()
        assert all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k], equal_nan=True) for k in a)
    a, b = deepcopy(first.result), deepcopy(second.result)
    a.pop("timings"), b.pop("timings")
    assert a == b


FIRST_TIME = "analysing video (first time only)"
REUSED = "using stored first-pass result"


@pytest.mark.parametrize("options, ranges", [
    pytest.param(OPTIONS, None, id="whole-video"),
    pytest.param(dict(OPTIONS, coverage_profile="stop-aware-v2"), SHORT, id="coverage"),
])
def test_reuse_skips_the_scan_and_changes_nothing(moving, tmp_path, options, ranges):
    run_once = lambda store=None: analyze(moving, store, options=options, ranges=ranges)
    plain, plain_metrics, plain_markers, _ = run_once()
    stored, _, _, said = run_once(tmp_path)
    assert said == [FIRST_TIME] and len(list(tmp_path.glob("*.npz"))) == 1
    reused, metrics, markers, said = run_once(tmp_path)

    assert said == [REUSED]
    assert ranges is not None or plain.result["status"] == "fine_decoded"
    assert_same(plain, stored)
    assert_same(plain, reused)
    assert plain_metrics["passes"] == 2 and metrics["passes"] == 1
    assert metrics["decoded"] == plain_metrics["decoded"] - FRAMES
    # The second pass sees the detector cache the scan would have left.
    assert markers.entries() == plain_markers.entries()


def test_reuse_keeps_the_scan_poses_of_a_static_target(moving, tmp_path):
    from posetrak.analysis.reusable_wand import decoder_reads_static
    if not decoder_reads_static():
        pytest.skip("the installed sync-device decoder predates static targets")
    path, video, target = moving
    static = (path, video, dict(target, static=True))
    plain, *_ = analyze(static, ranges=SHORT)
    analyze(static, tmp_path, ranges=SHORT)
    reused, metrics, _, said = analyze(static, tmp_path, ranges=SHORT)
    assert said == [REUSED] and metrics["passes"] == 1
    assert all("pose" in row for row in plain.result["scan"])
    assert any(row["pose"] is not None for row in plain.result["scan"])
    assert_same(plain, reused)


def test_range_refinement_reuses_the_whole_video_scan(moving, tmp_path):
    ranges = [dict(pts_segment=0, first_frame=120, end_frame=480)]
    analyze(moving, tmp_path)
    plain, *_ = analyze(moving, ranges=ranges)
    reused, metrics, _, said = analyze(moving, tmp_path, ranges=ranges)
    assert said == [REUSED]
    assert_same(plain, reused)
    assert metrics["decoded"] == 480  # nothing after the requested range


def test_changed_settings_are_named_and_recomputed(moving, tmp_path):
    analyze(moving, tmp_path, ranges=SHORT)
    other = dict(OPTIONS, scan_interval_s=.5)
    result, metrics, _, said = analyze(moving, tmp_path, options=other, ranges=SHORT)
    assert said == ["stored first-pass result not used: changed since it was stored: options",
                    FIRST_TIME]
    assert metrics["passes"] == 2
    assert_same(analyze(moving, options=other, ranges=SHORT)[0], result)


@pytest.mark.parametrize("damage", ["truncated", "altered"])
def test_damaged_file_is_recomputed_and_replaced(moving, tmp_path, damage):
    expected, *_ = analyze(moving, tmp_path, ranges=SHORT)
    path, = tmp_path.glob("*.npz")
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:200])
    else:
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        arrays["scan_quality"] = arrays["scan_quality"] + 1
        np.savez_compressed(path, **arrays)
    result, metrics, _, said = analyze(moving, tmp_path, ranges=SHORT)
    assert said[0].startswith("stored first-pass result not used: stored file is damaged")
    assert said[1] == FIRST_TIME and metrics["passes"] == 2
    assert_same(expected, result)
    assert analyze(moving, tmp_path, ranges=SHORT)[3] == [REUSED]


def test_stored_frame_list_that_differs_from_the_decode_is_dropped(moving, tmp_path):
    from posetrak.analysis import wand_first_pass

    expected, *_ = analyze(moving, tmp_path, ranges=SHORT)
    path, = tmp_path.glob("*.npz")
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays.pop("checksum")
    arrays["frame_pts"][1] += 1  # consistent file, wrong content
    arrays["checksum"] = np.asarray(wand_first_pass._checksum(arrays))
    np.savez_compressed(path, **arrays)

    result, _, _, said = analyze(moving, tmp_path, ranges=SHORT)
    assert said == [REUSED,
                    "stored first-pass result not used: Native source changed between passes",
                    FIRST_TIME]
    assert_same(expected, result)


def test_cancel_during_a_reused_analysis_keeps_the_stored_pass(moving, tmp_path):
    analyze(moving, tmp_path, ranges=SHORT)
    with pytest.raises(InterruptedError):
        analyze(moving, tmp_path, ranges=SHORT, cancelled=lambda: True)
    assert analyze(moving, tmp_path, ranges=SHORT)[3] == [REUSED]


def test_failure_to_store_does_not_fail_the_analysis(moving, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")
    result, _, _, said = analyze(moving, blocked, ranges=SHORT)
    assert said[0] == FIRST_TIME and said[1].startswith("first-pass result not stored: ")
    assert len(result.native_index) == FRAMES


def test_only_the_newest_results_of_a_source_are_kept(moving, tmp_path):
    from posetrak.analysis.wand_first_pass import KEEP_PER_SOURCE

    analyze(moving, tmp_path, ranges=SHORT)
    first, = tmp_path.glob("*.npz")
    older = [tmp_path / f"{first.name[:16]}-{n:016x}.npz" for n in range(KEEP_PER_SOURCE)]
    for age, path in enumerate(older, 1):
        shutil.copy(first, path)
        os.utime(path, (1000 - age, 1000 - age))
    analyze(moving, tmp_path, ranges=SHORT,
            options=dict(OPTIONS, scan_interval_s=.5))
    kept = set(tmp_path.iterdir())
    assert len(kept) == KEEP_PER_SOURCE and first in kept
    assert kept & set(older) == set(older[:KEEP_PER_SOURCE - 2])


def test_second_capture_analysis_decodes_each_file_once(capture, tmp_path):  # noqa: F811
    import json

    request, sources, output = capture
    store = tmp_path / "first-pass"
    seen = []
    run(capture, first_pass_dir=store, progress=seen.append)
    run((request, sources, tmp_path / "again"), first_pass_dir=store, progress=seen.append)
    said = [e["message"] for e in seen if e["stage"] == "first_pass"]
    assert said == [FIRST_TIME] * 3 + [REUSED] * 3
    results = [json.loads((p / "result.json").read_text()) for p in (output, tmp_path / "again")]
    # These videos show no wand, so there is no selected pass either.
    assert [v["file_metrics"]["passes"] for r in results for v in r["videos"]] == [1] * 3 + [0] * 3
    for first, second in zip(*(r["videos"] for r in results)):
        for key in ("windows", "scan", "domains", "tracking_counts", "status",
                    "frame_index_fingerprint"):
            assert first[key] == second[key]
