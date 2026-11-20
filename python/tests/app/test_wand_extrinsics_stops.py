# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from app.setup.box_video import StationaryRun, StationarySample
from app.setup import box_video
from app.setup.wand_extrinsics import CameraRunBinding, ClockGuard, select_stationary_stop_intersections
from posetrak.sync.values import FrameAddress, SupportKind, TimeEstimate


class _Clock:
    def __init__(self, camera_offsets=None, unsupported=None, predicted=None, unqualified=None, segments=None):
        self.ids = {f"v{i}": f"space{i}" for i in range(4)}
        self.videos = {video: SimpleNamespace(ledger=SimpleNamespace(id=index)) for video, index in self.ids.items()}
        self.offsets = camera_offsets or {}
        self.unsupported = unsupported or set()
        self.predicted = predicted or set()
        self.unqualified = unqualified or set()
        self.segments = segments or {}

    def address(self, video_id, ordinal):
        if ordinal < 0 or ordinal >= 100:
            raise ValueError("bad ordinal")
        return FrameAddress(video_id, ordinal, self.ids[video_id], ordinal, "1/120", self.segments.get(ordinal, 0))

    def time_for_frame(self, address):
        if address.ordinal in self.unsupported:
            return TimeEstimate(False, "outside_tested_envelope", frame_address=address)
        if address.ordinal in self.predicted or (address.video_id, address.ordinal) in self.predicted:
            return TimeEstimate(True, "ok", frame_address=address,
                time_s=address.ordinal / 120 + self.offsets.get(address.video_id, 0),
                support_kind=SupportKind.PREDICTED)
        if address.ordinal in self.unqualified or (address.video_id, address.ordinal) in self.unqualified:
            return TimeEstimate(True, "outside_tested_envelope", frame_address=address,
                time_s=address.ordinal / 120 + self.offsets.get(address.video_id, 0),
                support_kind=SupportKind.UNQUALIFIED)
        return TimeEstimate(True, "ok", frame_address=address,
            time_s=address.ordinal / 120 + self.offsets.get(address.video_id, 0),
            support_kind=SupportKind.OBSERVED)

    def frame_at_time(self, video_id, time_s, *, selection="nearest"):
        shifted = time_s - self.offsets.get(video_id, 0)
        ordinal = round(shifted * 120)
        address = self.address(video_id, ordinal)
        return self.time_for_frame(address)


def _runs(cameras=3, frames=(0, 12, 24, 36, 48)):
    result = {}
    for camera_idx in range(cameras):
        camera = f"cam{camera_idx}"
        run = StationaryRun(tuple(StationarySample(frame, (), (0.0, 0.0)) for frame in frames))
        result[camera] = [CameraRunBinding(camera, f"v{camera_idx}", f"space{camera_idx}", run, 1 / 120)]
    return result


def test_common_stop_uses_exact_guard_boundaries_and_counts_subset_once():
    result = select_stationary_stop_intersections(_runs(4), _Clock(), guards={c: ClockGuard(0.015) for c in _runs(4)})
    assert result.intersections
    assert result.unique_stop_count == 1
    four = next(x for x in result.intersections if len(x.cameras) == 4)
    assert four.start_s == pytest.approx(0.015)
    assert four.end_s == pytest.approx(0.385)
    assert four.pair_spread_s == 0


def test_changing_three_camera_subset_is_supported():
    result = select_stationary_stop_intersections(_runs(4), _Clock(), minimum_cameras=3)
    assert any(x.cameras == ("cam0", "cam1", "cam2") for x in result.intersections)
    assert any(x.cameras == ("cam1", "cam2", "cam3") for x in result.intersections)


def test_unsupported_observed_boundary_excludes_run_with_reason():
    result = select_stationary_stop_intersections(_runs(3), _Clock(unsupported={0}))
    assert not result.intersections
    assert all(row.reason == "unsupported_timing" for row in result.exclusions)
    assert result.refusal_reasons == ("too_few_observable_cameras", "unsupported_timing")


def test_unsupported_interior_sample_does_not_replace_observed_stop_frame():
    result = select_stationary_stop_intersections(_runs(3), _Clock(unsupported={6}))
    assert result.intersections
    assert all(frame.address.ordinal != 6 for frame in result.intersections[0].frames)


def test_unsupported_representative_frame_is_excluded():
    result = select_stationary_stop_intersections(_runs(3), _Clock(unsupported={24}))
    assert not result.intersections


def test_predicted_representative_frame_is_accepted_and_reported_by_default():
    result = select_stationary_stop_intersections(_runs(3), _Clock(predicted={("v0", 24)}))
    assert result.intersections
    assert result.intersections[0].support_mix == (("observed", 2), ("predicted", 1))
    assert result.support_mix_by_subset == ((("cam0", "cam1", "cam2"), (("observed", 2), ("predicted", 1))),)


def test_predicted_representative_frame_can_be_refused_explicitly():
    result = select_stationary_stop_intersections(_runs(3), _Clock(predicted={("v0", 24)}),
        accepted_support_kinds=(SupportKind.OBSERVED,))
    assert not result.intersections
    assert any(row.reason == "predicted_timing_excluded" for row in result.exclusions)
    assert "unsupported_timing" in result.refusal_reasons


def test_unqualified_clock_model_is_accepted_by_default_and_labelled():
    result = select_stationary_stop_intersections(_runs(3), _Clock(unqualified={("v0", 24)}))
    assert result.intersections
    assert result.intersections[0].support_mix == (("observed", 2), ("unqualified", 1))


def test_unqualified_frame_can_be_refused_explicitly():
    result = select_stationary_stop_intersections(_runs(3), _Clock(unqualified={("v0", 24)}),
        accepted_support_kinds=(SupportKind.OBSERVED, SupportKind.PREDICTED))
    assert not result.intersections
    assert any(row.reason == "unqualified_timing_excluded" for row in result.exclusions)


def test_empty_support_policy_is_rejected():
    with pytest.raises(ValueError, match="at least one timing support class"):
        select_stationary_stop_intersections(_runs(3), _Clock(), accepted_support_kinds=())


def test_wrong_source_identity_is_reported():
    runs = _runs(3)
    binding = runs["cam0"][0]
    runs["cam0"] = [CameraRunBinding("cam0", binding.video_id, "wrong-index-space", binding.run, 1 / 120)]
    result = select_stationary_stop_intersections(runs, _Clock())
    assert any(row.reason == "wrong_source_identity" for row in result.exclusions)
    assert "incompatible_source_or_intrinsics_binding" in result.refusal_reasons


def test_pts_reset_inside_run_is_excluded():
    result = select_stationary_stop_intersections(_runs(3), _Clock(segments={24: 1}))
    assert not result.intersections
    assert any(row.reason == "pts_reset_or_nonmonotonic_time" for row in result.exclusions)


def test_one_frame_perturbation_is_reported_for_a_short_stop():
    # The fourth camera is shifted one 120-fps frame relative to a 150-ms run.
    runs = _runs(4, frames=(0, 6, 12, 18))
    result = select_stationary_stop_intersections(runs, _Clock(camera_offsets={"v3": 1 / 120}),
        guards={f"cam{i}": ClockGuard(0.015) for i in range(4)})
    assert result.intersections
    assert max(x.pair_spread_s for x in result.intersections) == pytest.approx(1 / 120)


def test_unknown_clock_bound_uses_labelled_provisional_guard():
    result = select_stationary_stop_intersections(_runs(3), _Clock(), guards={"cam0": ClockGuard(None)})
    assert result.intersections
    assert any("provisional 15 ms" in s for s in result.intersections[0].guard_sources)


def test_scan_retains_detection_samples_and_breaks_on_motion_and_occlusion(monkeypatch):
    class Detector:
        def detect(self, _image, *, video_id, frame_idx):
            if frame_idx == 30:  # one missed sample is an occlusion boundary
                return []
            x = 18.0 if frame_idx >= 18 else 0.0
            corner = SimpleNamespace(px=x, py=0.0)
            return [SimpleNamespace(corners=[corner])]

    monkeypatch.setattr(box_video, "iter_frames", lambda *_a, **_k: ((n, None) for n in range(0, 60, 6)))
    runs = box_video.scan_stationary_runs("unused", Detector, 0, 60, sample_stride=6,
        max_centroid_move_px=6, min_run_samples=3, workers=1)
    assert len(runs) == 2
    assert [sample.frame_idx for sample in runs[0].samples] == [0, 6, 12]
    assert [sample.frame_idx for sample in runs[1].samples] == [36, 42, 48, 54]
    assert len(runs[0].samples[0].detections) == 1
    assert [run.representative_frame for run in runs] == [6, 42]
