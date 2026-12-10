# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What a calibration can use: coverage of a range by dot, pose and mask runs, the choice, the parts."""
import pytest
from importlib.resources import files

from posetrak.markers import coverage
from posetrak.markers.coverage import Candidate
from tests.db.deletion_session import row
from tests.markers.test_placements import session  # noqa: F401


def test_share_and_merge():
    assert coverage.merge([(5, 7), (0, 2), (1, 3)]) == [(0, 3), (5, 7)]
    assert coverage.share([(0, 3), (5, 7)], 0, 10) == pytest.approx(0.5)
    assert coverage.share([], 0, 10) == 0.0 and coverage.share([(0, 1)], 5, 5) == 0.0


def test_a_range_is_covered_only_when_every_window_is():
    assert coverage.covers([(100, 220)], 111, 219)
    assert not coverage.covers([(262, 272)], 250, 280)
    assert not coverage.covers([(0, 50), (53, 100)], 0, 100)        # a gap of 3 s inside
    assert coverage.covers([(0, 50), (50.05, 100)], 0, 100)         # a frame's gap is none
    assert coverage.covers([(0, 4)], 0, 4)                          # shorter than a window: one window


def test_covered_part_is_the_longest_stretch_at_least_one_window_long():
    assert coverage.covered_part([(262, 272)], 250, 280) == (262, 272)
    assert coverage.covered_part([(0, 5), (10, 30)], 0, 40) == (10, 30)
    assert coverage.covered_part([(0, 5)], 0, 40) is None


def test_the_run_covering_most_is_first_then_the_newest():
    a, b, c = (Candidate(i, i, created, spans) for i, created, spans in
               (("a", "2026-01-01", [(0, 5)]), ("b", "2026-01-02", [(0, 10)]), ("c", "2026-01-03", [(0, 10)])))
    assert [x.id for x in coverage.choose([a, b, c], 0, 10)] == ["c", "b", "a"]


@pytest.fixture
def dots(session):  # noqa: F811
    conn, _base, _ = session
    row(conn, "detection_runs", id="dots", shot_id="capture", detector_type="aruco", time_start_s=0.0)

    def put(video, first, last, step=3):
        for f in range(first, last + 1, step):
            row(conn, "detection_keypoints", detection_run_id="dots", shot_video_id=video, video_frame=f,
                region_type="dots")
    return conn, put


def test_dot_coverage_is_where_two_cameras_were_processed_with_gaps_left(dots):
    conn, put = dots
    put("v1", 0, 900)                         # 0-30 s
    put("v2", 5000, 5300)                     # its first row is at the run's start; 0-10 s
    assert coverage.dot_spans(conn, "dots") == [(0.0, 10.0)]
    put("v2", 5303, 5600)                     # on to 20 s
    put("v3", 100, 400)                       # a third camera adds nothing to the two
    assert coverage.dot_spans(conn, "dots") == [(0.0, 20.0)]


def test_a_stretch_without_rows_is_a_gap(dots):
    conn, put = dots
    for video in ("v1", "v2"):
        put(video, 0, 300)
        put(video, 600, 900)                  # 10 s without rows
    assert coverage.dot_spans(conn, "dots") == [(0.0, 10.0), (20.0, 30.0)]


def test_one_camera_is_enough_for_a_run_of_one(dots):
    conn, put = dots
    put("v1", 0, 300)
    assert coverage.dot_spans(conn, "dots") == [(0.0, 10.0)]


def test_pose_coverage_leaves_gaps_where_the_track_is_lost(session):  # noqa: F811
    conn, _base, _ = session
    row(conn, "tracking_runs", id="run", status="complete")
    for i in range(0, 300):
        t = i / 30 + (5.0 if i >= 150 else 0.0)                      # 5 s missing after 5 s
        row(conn, "tracking_results", run_id="run", tracker_step=i, timestamp_s=t, is_smoothed=1, tracking_lost=0)
    row(conn, "tracking_results", run_id="run", tracker_step=999, timestamp_s=7.0, is_smoothed=1, tracking_lost=1)
    spans = coverage.pose_spans(conn, "run")
    assert [(round(a, 2), round(b, 2)) for a, b in spans] == [(0.0, 4.97), (10.0, 14.97)]


def test_parts_are_the_modules_that_fit_the_skeleton(session):  # noqa: F811
    from posetrak.db.manage_skeleton import import_skeleton_str

    conn, base, _ = session
    body = import_skeleton_str(conn, (files("posetrak") / "data/skeletons/default_female.yaml").read_text("utf-8"),
                               name="body")
    assert coverage.fitting_modules(conn, body) == ["arm", "head", "leg", "torso"]
    assert coverage.fitting_modules(conn, base) == []          # a prop with one bone has none of the body's parts
    assert coverage.fitting_modules(conn, None) == []


def test_sets_are_named_and_twins_told_apart_by_date(session):  # noqa: F811
    conn, _base, _ = session
    for i, (name, date) in enumerate((("calibration", "2026-01-01"), ("calibration", "2026-02-01"), ("", "2026-03-01"))):
        row(conn, "marker_placement_sets", id=f"s{i}", subject_id="person", name=name, created_at=date, origin="calibrate")
    names = [n for _, n in coverage.set_names(conn, "person")]
    assert names == ["Ann placements 3", "calibration · 2026-02-01", "calibration · 2026-01-01"]


def test_a_calibration_pose_is_offered_after_the_tracking_runs_and_never_taken_by_itself(session):  # noqa: F811
    from posetrak.db.run_names import CALIBRATION_POSE_VERSION
    from posetrak.db.trial_sync import last_tracked_skeleton

    conn, base, _ = session
    row(conn, "detection_runs", id="pose-detection", shot_id="capture")
    row(conn, "pose_observation_sequences", id="seq", shot_id="capture", detection_run_id="pose-detection")
    for run, ran_at, version in (("tracked", "2026-01-01", "1.0"), ("fitted", "2026-01-02", CALIBRATION_POSE_VERSION)):
        row(conn, "tracking_runs", id=run, observation_sequence_id="seq", status="complete", ran_at=ran_at,
            posetrak_version=version, skeleton_id=base)
        row(conn, "tracking_run_persons", run_id=run, person_id=0, subject_id="person", skeleton_id=base)
    found = coverage.pose_candidates(conn, "capture", "person")
    assert [c.id for c in found] == ["tracked", "fitted"]
    found[0].spans, found[1].spans = [(0, 2)], [(0, 10)]
    assert [c.id for c in coverage.choose(found, 0, 10)] == ["tracked", "fitted"]
    found[0].spans = []                       # nothing else covers the range
    assert coverage.choose(found, 0, 10)[0].id == "fitted"
    assert last_tracked_skeleton(conn, "capture", "person", None)[1] == "2026-01-01"
