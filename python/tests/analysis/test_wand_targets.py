# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Surveyed targets kept with a session, and the target chosen by the tags a capture shows."""

import json
import os

import cv2
import numpy as np
import pytest

from posetrak.analysis.wand_targets import (
    capture_tag_ids, choose_for_capture, choose_target, keep_daemon_target, store_target, stored_targets,
)
from posetrak.analysis.wand_demonstrator import read_target
from posetrak.data.wand import TARGET_PATH


def _target(target_id, tags):
    return dict(schema="sync-device.wand-target.v1", id=target_id, dictionary="DICT_4X4_1000",
                markers=[dict(id=k, corners=[]) for k in tags], banks=[], static=True)


def test_targets_are_stored_beside_the_session_and_listed_newest_first(tmp_path):
    session = tmp_path / "s.db"
    old = store_target(session, _target("old", [70]))
    os.utime(old, (1, 1))
    store_target(session, _target("new", [72]))
    (old.parent / "new.survey-report.json").write_text("{}", encoding="utf-8")

    assert old == tmp_path / "s.wand-targets" / "old.json"
    assert [t["id"] for _, t in stored_targets(session)] == ["new", "old"]
    with pytest.raises(ValueError, match="already stored"):
        store_target(session, _target("old", [70]))


def test_a_beacon_whose_tags_are_seen_wins_over_the_wand(tmp_path):
    session = tmp_path / "s.db"
    assert choose_target(session, {51, 52}).path == TARGET_PATH
    first = store_target(session, _target("two", [70, 71]))
    os.utime(first, (1, 1))
    store_target(session, _target("one", [70, 99]))

    choice = choose_target(session, {50, 51, 52, 53, 70, 71})
    assert choice.path == first and "2 of its 2 markers (70, 71) seen" in choice.reason
    assert choose_target(session, {70, 71, 99}).path.name == "one.json"  # a tie goes to the newest
    assert choose_target(session, {70}).path == TARGET_PATH  # one tag may be a room marker of that id
    store_target(session, _target("single", [80]))
    assert choose_target(session, {80}).path.name == "single.json"
    wand = choose_target(session, {51})
    assert wand.path == TARGET_PATH and "markers seen: 51" in wand.reason


def test_the_daemons_target_is_used_where_no_newer_survey_of_the_beacon_is_stored(tmp_path):
    session, request = tmp_path / "s.db", tmp_path / "request.json"

    def daemon_uses(target, at):
        request.write_text(json.dumps(dict(target=target)), encoding="utf-8")
        os.utime(request, (at, at))
        keep_daemon_target(session, request)

    daemon_uses(_target("theirs", [70, 71]), 100)
    for seen in ({70, 71}, {70}, {51}, set()):  # also where the daemon would not see enough of it
        choice = choose_target(session, seen)
        assert json.loads(choice.path.read_text(encoding="utf-8"))["id"] == "theirs"
        assert "the capture daemon's target theirs" in choice.reason
    survey = store_target(session, _target("again", [70, 71]))
    os.utime(survey, (200, 200))
    keep_daemon_target(session, request)  # started again: the survey is still the newer one
    assert choose_target(session, {70, 71}).path == survey
    daemon_uses(_target("newest", [70, 71]), 300)
    assert "newest" in choose_target(session, {70, 71}).reason

    request.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no target"):
        keep_daemon_target(session, request)
    keep_daemon_target(session, None)
    assert [t["id"] for _, t in stored_targets(session)] == ["again"]
    assert choose_target(session, {51}).path == TARGET_PATH


def test_the_survey_a_capture_was_timed_with_goes_before_the_daemons_and_the_wand(tmp_path):
    session, own = tmp_path / "s.db", tmp_path / "request.json"
    own.write_text(json.dumps(dict(target=_target("beacon-20260301-100000", [70, 71]), videos=[{}],
                                   options=dict(quick=True))), encoding="utf-8")
    assert read_target(own)[1] == {}  # they were for the analysis it was made for
    choice = choose_for_capture(session, [], own)
    assert choice.path == own and "beacon-20260301-100000, which the capture was timed with" in choice.reason

    daemon = tmp_path / "daemon.json"
    daemon.write_text(json.dumps(dict(target=_target("daemon", [70, 71]))), encoding="utf-8")
    keep_daemon_target(session, daemon)
    store_target(session, _target("beacon-20260228", [70, 71]))
    os.utime(tmp_path / "s.wand-targets" / "beacon-20260228.json", (1, 1))
    for seen in ({70, 71}, set()):
        assert choose_target(session, seen, own).path == own
    assert choose_for_capture(session, [], own).path == own  # with other surveys stored, too
    (tmp_path / "s.wand-targets" / "capture-daemon.json").unlink()
    assert choose_target(session, {70, 71}, own).path == own  # an older survey
    newer = store_target(session, _target("beacon-20260301-120000", [70, 71]))
    assert choose_target(session, {70, 71}, own).path == newer
    assert choose_target(session, set(), own).path == own


def test_videos_are_searched_only_when_a_beacon_is_stored(tmp_path):
    path = tmp_path / "tag.avi"
    tag = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000), 70, 120)
    frame = np.full((240, 320, 3), 255, np.uint8)
    frame[60:180, 100:220] = tag[..., None]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(20):
        writer.write(frame)
    writer.release()

    assert capture_tag_ids([path, tmp_path / "missing.mp4"], {"DICT_4X4_1000"}) == {70}

    class Video:
        pass

    video = Video()
    video.path = str(path)
    session = tmp_path / "s.db"
    assert "no surveyed beacon" in choose_for_capture(session, [video]).reason
    store_target(session, _target("beacon", [70]))
    assert choose_for_capture(session, [video]).path.name == "beacon.json"
