# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Which frames a dot background is made of, and when a cached background is another one."""
from types import SimpleNamespace

from posetrak.detection.dot_check import CheckVideo
from posetrak.detection.marker_pipeline import background_sample_frames

GOP = 40


def test_enough_key_frames_are_spread_over_the_range():
    keys = set(range(0, 4000, GOP))
    chosen = background_sample_frames(range(4000), keys, 10)
    assert len(chosen) == 10 and set(chosen) <= keys
    assert chosen == sorted(chosen) and chosen[0] < 400 and chosen[-1] > 3600


def test_too_few_key_frames_use_all_and_fill_with_the_frames_just_after():
    keys = set(range(0, 400, GOP))                      # 10 key frames, 15 samples wanted
    chosen = background_sample_frames(range(400), keys, 15)
    assert len(chosen) == 15 and keys <= set(chosen)
    extra = set(chosen) - keys
    assert all(f % GOP == 1 for f in extra)             # one frame after a key frame costs least
    assert len({f // GOP for f in extra}) == 5          # spread over different key frames


def test_fill_goes_to_the_second_frame_when_the_first_is_used_up():
    keys = {0, 40}
    assert background_sample_frames(range(80), keys, 6) == [0, 1, 2, 40, 41, 42]


def test_a_range_inside_one_group_is_filled_after_the_key_frame_before_it():
    assert background_sample_frames(range(10, 20), {0, 40}, 3) == [10, 11, 12]


def test_without_a_frame_list_the_frames_are_evenly_spaced():
    assert background_sample_frames(range(100, 1100), None, 10) == list(range(100, 1100, 100))
    assert background_sample_frames(range(100, 1100), frozenset(), 10) == list(range(100, 1100, 100))


def _video(keyframes, count=10):
    video = object.__new__(CheckVideo)
    video.cam = SimpleNamespace(shot_video_id="v", file_path="missing.mp4")
    video.config = SimpleNamespace(uses_background=lambda: True, bg_sample_count=count, mask_seg_run=None,
                                   mask_revision=None, mask_margin_px=0)
    video._ordinals, video._decoder, video._keyframes = range(1000), object(), keyframes
    return video


def test_the_cache_key_names_the_frames_so_another_choice_is_another_background():
    even, keyed = _video(None), _video(set(range(0, 1000, 120)))
    assert even.background_key() != keyed.background_key()
    assert keyed.background_key() == _video(set(range(0, 1000, 120))).background_key()
    assert keyed.background_key() != _video(set(range(0, 1000, 40))).background_key()
