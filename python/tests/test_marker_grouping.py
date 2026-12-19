# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Cross-camera grouping of dot tracklets (posetrak.markers.grouping) on synthetic cameras."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")

from posetrak.markers.bones import camera_residuals, marker_observations  # noqa: E402
from posetrak.markers.grouping import PairErrors, build_groups, pairwise_stats, partner_frames  # noqa: E402

from .test_marker_bones import _camera, _project  # noqa: E402

_TARGET = np.array([0.0, 0.0, 1.0])
_STATES = {
    "a": _camera(np.array([3.0, 0.0, 1.5]), _TARGET),
    "b": _camera(np.array([0.0, 3.0, 1.5]), _TARGET),
    "c": _camera(np.array([-2.0, -2.0, 2.5]), _TARGET),
}
_SVIDS = {cam: cam for cam in _STATES}
_FRAMES = range(60)


class _Sync:
    def frame_to_global_time(self, frame, _svid):
        return frame / 60

    def lookup(self, t, _svid):
        return round(t * 60)


def _marker(frame: int) -> np.ndarray:
    return _TARGET + np.array([0.2 * np.sin(frame / 20), 0.2 * np.cos(frame / 20), 0.1])


def _behind(frame: int) -> np.ndarray:
    """A second marker on camera a's ray through the first: a and any third camera agree on it."""
    centre = -_STATES["a"].R.T @ _STATES["a"].t.ravel()
    return centre + 1.2 * (_marker(frame) - centre)


def _tracklet(cam, point, frames=_FRAMES):
    return {f: _project(_STATES[cam], point(f)) for f in frames}


def _groups(tracklets):
    groups, _ = build_groups(tracklets, _STATES, _Sync(), _SVIDS, 5, 3.0, 6.0, 1.5)
    return [g["members"] for g in groups]


def test_the_tracklets_of_one_marker_form_one_group():
    tracklets = {cam: {1: _tracklet(cam, _marker)} for cam in _STATES}
    assert _groups(tracklets) == [[("a", 1), ("b", 1), ("c", 1)]]


def test_a_pair_link_that_leaves_a_member_off_the_group_point_is_refused():
    # c follows another marker that lines up with this one as seen from a, but not from b
    tracklets = {"a": {1: _tracklet("a", _marker)}, "b": {1: _tracklet("b", _marker)},
                 "c": {1: _tracklet("c", _behind, range(30))}}
    assert _groups(tracklets) == [[("a", 1), ("b", 1)]]


def test_two_tracklets_of_one_camera_at_the_same_time_do_not_join():
    # a sees both markers along one ray; b and c each see one of them
    tracklets = {"a": {1: _tracklet("a", _marker)}, "b": {1: _tracklet("b", _marker), 2: _tracklet("b", _behind)}}
    for members in _groups(tracklets):
        assert len({cam for cam, _ in members}) == len(members)


def test_tracklets_of_one_camera_that_follow_each_other_stay_together():
    tracklets = {"a": {1: _tracklet("a", _marker)},
                 "b": {1: _tracklet("b", _marker, range(30)), 2: _tracklet("b", _marker, range(30, 60))}}
    assert _groups(tracklets) == [[("a", 1), ("b", 1), ("b", 2)]]


def test_camera_residuals_single_out_the_camera_that_is_off():
    tracklets = {cam: {1: _tracklet(cam, _marker)} for cam in _STATES}
    tracklets["c"][1] = {f: (x, y + 20.0) for f, (x, y) in tracklets["c"][1].items()}
    residuals = camera_residuals(
        marker_observations([(cam, 1) for cam in _STATES], tracklets, _Sync(), _SVIDS), _STATES)
    assert residuals["c"] > 3.0 and max(residuals, key=residuals.get) == "c"


def test_a_precomputed_frame_partner_map_gives_the_pair_statistics_of_the_sync_table():
    a, b = _tracklet("a", _marker, range(0, 50)), _tracklet("b", _marker, range(10, 60))
    args = (_Sync(), "a", "b", _STATES["a"], _STATES["b"], 5)
    assert pairwise_stats(a, b, *args) == pairwise_stats(a, b, *args, partner_frames(a, _Sync(), "a", "b"))


def test_the_pair_statistics_of_a_trial_are_those_of_each_pair_alone():
    tracklets = {
        "a": {1: _tracklet("a", _marker, range(0, 40)), 2: _tracklet("a", _behind, range(0, 40)),
              3: _tracklet("a", _marker, range(38, 60)), 9: _tracklet("a", _marker, range(0, 3))},
        "b": {1: _tracklet("b", _marker, range(5, 60)), 2: _tracklet("b", _behind, range(0, 30))},
        "c": {1: _tracklet("c", _marker)},
    }
    _, pairs = build_groups(tracklets, _STATES, _Sync(), _SVIDS, 5, 3.0, 6.0, 1.5)
    alone = {}
    for cam_a, cam_b in (("a", "b"), ("a", "c"), ("b", "c")):
        for tid_a, a in tracklets[cam_a].items():
            for tid_b, b in tracklets[cam_b].items():
                stats = pairwise_stats(a, b, _Sync(), cam_a, cam_b, _STATES[cam_a], _STATES[cam_b], 5)
                if stats is not None:
                    alone[tuple(sorted([(cam_a, tid_a), (cam_b, tid_b)]))] = stats
    assert pairs.keys() == alone.keys() and len(pairs) > 5
    assert pairs == alone


def test_windows_that_overlap_give_the_same_pair_statistics_when_they_share_errors():
    def window(lo, hi):
        return {cam: {1: _tracklet(cam, _marker, range(lo, hi)), 2: _tracklet(cam, _behind, range(lo, hi))}
                for cam in _STATES}

    reuse = PairErrors()
    args = (_STATES, _Sync(), _SVIDS, 5, 3.0, 6.0, 1.5)
    for lo, hi in ((0, 40), (20, 60), (40, 60)):
        groups, pairs = build_groups(window(lo, hi), *args, reuse)
        alone_groups, alone = build_groups(window(lo, hi), *args)
        assert pairs == alone and groups == alone_groups and len(pairs) > 5
