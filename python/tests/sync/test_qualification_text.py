# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
import pytest

from posetrak.sync import qualification_text
from posetrak.sync.qualification_text import advice, camera_problem, explain, problem_words


def test_reasons_name_the_camera_and_say_what_to_do():
    lines = explain(
        ["held_out_refit_comparison_graph_disconnected", "held_out_comparison_graph_disconnected",
         "c1:domain0:local_rejection", "c2:not_fine_decoded", "something_new"],
        {"c1": "gopro 1", "c2": "gopro 2"})

    assert len(lines) == 4  # the two disconnected graphs have one remedy
    assert "check windows" in lines[0]
    assert lines[1].startswith("gopro 1: some frames")
    assert lines[2].startswith("gopro 2: ") and "leave it out" in lines[2]
    assert lines[3] == "something_new"


NAMES = {"c1": "gopro 1", "c2": "gopro 2"}


@pytest.mark.parametrize("reasons,options,words", [
    ([], {}, None),
    (["c1:domain0:local_rejection", "c1:only_quick"], {}, None),
    (["c1:domain0:insufficient_calibration", "c1:none_timing", "c1:only_quick"], dict(quick=["c1"]), "gopro 1 did not read"),
    (["c1:none_timing", "c2:none_timing", "fewer_than_two_timed_cameras"], dict(timed=False), "No camera saw the beacon"),
    (["c1:none_timing", "leds_not_at_survey"], dict(timed=False), "survey the beacon again"),
    (["c1:beacon_not_seen_long_enough", "c1:none_timing"], dict(quick=["c1"]), "--whole"),
    (["c1:no_video"], {}, "Copy the video of gopro 1"),
    (["c1:failed", "c2:failed"], {}, "gopro 1, gopro 2"),
    (["no_common_observed_span"], dict(quick=["c1"]), "--whole"),
    (["not_compared"], {}, "in view of both"),
    (["missing_target_file"], {}, None),
])
def test_one_sentence_says_what_to_do(reasons, options, words):
    text = advice(reasons, NAMES, **options)
    if words is None:
        assert text is None
        return
    assert words in text and text.endswith(".")
    assert not any(code in text for code in ("domain0", "_", "c1", "c2", "{"))


def test_a_video_read_whole_is_not_to_be_read_whole_again():
    reasons = ["c1:domain0:unresolved_epoch_contradiction"]
    assert "--whole" in advice(reasons, NAMES, quick=["c1"])
    assert "--whole" not in advice(reasons, NAMES, quick=["c2"])


def test_every_shared_advice_exists():
    assert set(qualification_text._SAME_ADVICE.values()) <= set(qualification_text._ADVICE)


def test_why_a_camera_has_no_timing_in_a_few_words():
    reasons = ["a:none_timing", "a:beacon_not_seen_long_enough", "b:domain0:unresolved_epoch_contradiction", "not_compared"]

    def why(camera, analysed=True, left_out=()):
        return camera_problem(reasons, camera, analysed=analysed, left_out=left_out)

    assert problem_words(why("a"), 1) == "it saw the beacon too briefly"
    assert problem_words(why("a"), 2, beacon=False) == "they saw the wand too briefly"
    assert problem_words(why("b"), 1) == "the clock does not fit all of the video"
    assert problem_words(why("c", analysed=False), 1) == "the video came after the timing"
    assert problem_words(why("c", analysed=False, left_out=("c",)), 2) == "the videos did not fit the others"
    assert why("c") == "" and problem_words("", 1) == ""
