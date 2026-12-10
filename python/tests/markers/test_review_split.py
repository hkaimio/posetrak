# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Split tracklets, the order of review, undo and the slot list of the dot review."""

import os
import sqlite3

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.ui.dot_timeline import ReviewData, SlotPicker, Tracklet, likely_slots  # noqa: E402
from posetrak.db.db import (  # noqa: E402
    _migrate_session_v61_to_v62, _migrate_session_v85_to_v86, _migrate_session_v86_to_v87,
    _migrate_session_v88_to_v89,
)
from posetrak.markers.review import Proposal, load_edits, tracklet_rules, write_rules  # noqa: E402


class Data(ReviewData):
    """Review data over an in-memory edit store, at ten frames a second."""

    def __init__(self, tracklets):
        self.conn = sqlite3.connect(":memory:")
        _migrate_session_v61_to_v62(self.conn)
        _migrate_session_v85_to_v86(self.conn)
        _migrate_session_v86_to_v87(self.conn)
        _migrate_session_v88_to_v89(self.conn)
        self.conn.execute("ALTER TABLE dot_assignment_proposals ADD COLUMN unsettled_previous_slot TEXT")
        self.trial_id, self.detection_run_id = "trial", "det"
        self.tracklets = {}
        for cam, tid, first, last, slot, confidence in tracklets:
            p = Proposal(cam, tid, first, last, slot, 1.0, 1.0, "alone", confidence)
            self.tracklets.setdefault(cam, {})[tid] = Tracklet(cam, tid, first, last, {}, p)
        self._load_edits()
        self.undo = []

    def time_of(self, cam, frame):
        return frame / 10.0

    def rows(self):
        return load_edits(self.conn, "trial", "det")


def test_a_split_gives_parts_that_are_decided_separately(tmp_path):
    data = Data([("c", 1, 0, 99, "a", "high")])
    t = data.tracklets["c"][1]
    assert not data.split(t, 0) and not data.split(t, 100)
    assert data.split(t, 40) and not data.split(t, 40)
    assert data.parts_of(t) == [(0, 39), (40, 99)]
    # two parts with the same slot stay two bars
    assert data.segments_of(t) == [(0, 39, "a", "proposal"), (40, 99, "a", "proposal")]
    data.decide(t, (40, 99), "assign", "b")
    assert data.segments_of(t) == [(0, 39, "a", "proposal"), (40, 99, "b", "edit")]
    assert data.needs_review(t, (0, 39)) and not data.needs_review(t, (40, 99))
    data.decide(t, (0, 39), "assign", "a")

    data.conn.execute("CREATE TABLE camera_instances (id TEXT PRIMARY KEY, label TEXT)")
    data.conn.execute("INSERT INTO camera_instances VALUES ('c', 'cam')")
    path = tmp_path / "rules.csv"
    write_rules(data.conn, tracklet_rules(data.conn, "trial", "det"), path)   # the split is not a rule
    assert path.read_text().splitlines()[1:] == ["cam,1,40,99,assign,b", "cam,1,0,39,assign,a"]

    data.join(t)
    assert data.parts_of(t) == [(0, 99)]
    assert data.segments_of(t) == [(0, 39, "a", "edit"), (40, 99, "b", "edit")]


def test_a_decision_from_before_a_split_stays_on_both_parts():
    data = Data([("c", 1, 0, 99, "a", "high")])
    t = data.tracklets["c"][1]
    data.decide(t, (0, 99), "assign", "b")
    assert data.rows()[0].first_frame is None and data.rows()[0].method == "one"
    data.split(t, 50)
    assert [s[2] for s in data.segments_of(t)] == ["b", "b"]
    data.decide(t, (50, 99), "reject", None)
    data.clear(t, (50, 99))                                   # only what lies within the part
    assert [s[2] for s in data.segments_of(t)] == ["b", "b"]
    data.clear(t)
    assert data.parts_of(t) == [(0, 49), (50, 99)] and [e.kind for e in data.rows()] == ["split"]


def test_a_forbid_reaching_into_a_part_leaves_it_to_be_decided():
    data = Data([("c", 1, 0, 99, "a", "high")])
    t = data.tracklets["c"][1]
    data.add(t, "forbid", "a", 0, 42)
    assert data.needs_review(t, (0, 99))
    data.split(t, 40)
    assert not data.needs_review(t, (0, 39)) and data.needs_review(t, (40, 99))


def test_undo_puts_removed_edits_back_as_they_were():
    data = Data([("c", 1, 0, 99, "a", "high"), ("c", 2, 0, 9, "b", "high")])
    t = data.tracklets["c"][1]
    data.add(t, "forbid", "a")
    data.add(t, "assign", "x")
    before = data.rows()
    data.clear(t)
    data.undo_last()
    assert data.rows() == before
    data.accept_all_high("c")
    assert [(e.tracklet_id, e.method) for e in data.rows()[2:]] == [(2, "bulk")]
    while data.undo_last():
        pass
    assert data.rows() == []


def test_next_part_visits_every_undecided_proposal_once_in_time_order():
    data = Data([("a", 1, 50, 59, "s", "high"), ("a", 2, 10, 19, "s", "review"), ("a", 3, 10, 19, "s", "high"),
                 ("a", 4, 0, 9, None, "none"), ("b", 1, 0, 9, "s", "medium"), ("b", 2, 30, 80, "s", "high")])
    data.split(data.tracklets["b"][2], 60)

    def walk(**kw):
        seen, at = [], None
        while True:
            at = data.next_part("a", at, **kw)
            key = (at[0].camera_id, at[0].tracklet_id, at[1][0])
            if key in seen:
                return seen
            seen.append(key)

    assert walk() == [("a", 2, 10), ("a", 3, 10), ("a", 1, 50), ("b", 1, 0), ("b", 2, 30), ("b", 2, 60)]
    assert walk(by_time=True) == [("b", 1, 0), ("a", 2, 10), ("a", 3, 10), ("b", 2, 30), ("a", 1, 50), ("b", 2, 60)]
    assert walk(check_only=True) == [("a", 2, 10), ("b", 1, 0)]
    at = data.next_part("a", None)
    data.decide(*at, "assign", "s")                       # deciding the current one keeps the place
    assert data.next_part("a", at)[0].tracklet_id == 3
    assert data.next_part("b", None)[0].camera_id == "b"  # without a selection, the focused camera first


def test_stepping_goes_along_a_slot_row_before_the_next():
    data = Data([("a", 1, 0, 9, "s", "high"), ("a", 2, 20, 29, "u", "review"), ("a", 3, 40, 49, "s", "high"),
                 ("a", 4, 60, 69, "u", "high"), ("b", 1, 0, 9, "u", "high")])
    data.group_of = {"s": "g", "u": "g"}

    def ids(found):
        return found[0].camera_id, found[0].tracklet_id

    first = data.next_part("a", None)
    assert ids(first) == ("a", 1)
    data.decide(*first, "assign", "u")                    # the walk stays on the row it was on
    assert ids(data.next_part("a", first, row="s")) == ("a", 3)
    third = data.next_part("a", first, row="s")
    assert ids(data.next_part("a", third)) == ("a", 2)    # after the row, the next one
    assert ids(data.next_part("a", first, row="s", next_row=True)) == ("a", 2)
    assert ids(data.next_part("a", (data.tracklets["a"][2], (20, 29)), next_row=True)) == ("b", 1)
    assert ids(data.next_part("a", (data.tracklets["a"][2], (20, 29)), check_only=True)) == ("a", 2)   # wraps
    # M goes by rows also when N goes by time
    assert ids(data.next_part("a", first, by_time=True, row="s", next_row=True)) == ("a", 2)
    assert ids(data.next_part("a", first, by_time=True, row="s")) == ("b", 1)


def test_likely_slots_takes_at_most_four_from_history():
    positions = {n: (i * 0.1, 0.0, 0.0) for i, n in enumerate("abcdefghij")}
    history = [("a", s) for s in "jihgf"]
    assert likely_slots("a", "a", history, positions) == ["f", "g", "h", "i", "b", "c", "d", "e"]


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_slot_list_filters_and_takes_a_number(app):
    groups = {"arm": ["wrist", "elbow"], "prop": ["dot1", "dot2"]}
    picker = SlotPicker(None, ["elbow", "dot2"], groups)
    picker.box.setText("2")
    assert picker.slot == "dot2"
    picker = SlotPicker(None, ["elbow"], groups)
    picker.box.setText("dot")
    picker.box.setText("dot2")                            # a digit after text filters
    assert picker.slot is None
    assert picker.list.currentItem().text().strip() == "dot2"


class _NoFrames:
    """A frame service that never has a picture."""

    def __init__(self, cameras):
        from types import SimpleNamespace
        self.frame_ready = self.frame_missing = SimpleNamespace(connect=lambda *_: None)

    def request(self, *_):
        return False

    def is_missing(self, *_):
        return False

    def is_unavailable(self, *_):
        return False

    def get(self, *_):
        return None

    def shutdown(self):
        pass


def test_the_keys_split_assign_and_step(app, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMenu

    import app.ui.dot_timeline as dot_timeline
    import app.ui.dot_view as dot_view

    class Menu(QMenu):
        def exec(self, *_):
            pass

    monkeypatch.setattr(dot_view, "FrameService", _NoFrames)
    monkeypatch.setattr(dot_view, "QMenu", Menu)
    data = Data([("a", 1, 0, 99, "s", "high"), ("a", 2, 200, 299, "s", "review"), ("b", 1, 0, 99, "u", "high")])
    data.groups, data.group_of = {"g": ["s", "u"]}, {"s": "g", "u": "g"}
    data.positions = {"s": (0.0, 0.0, 0.0), "u": (1.0, 0.0, 0.0)}
    data.svid_by_cam, data.videos, data.labels = {"a": "va", "b": "vb"}, {"a": "", "b": ""}, {}
    data.frame_at = lambda cam, t: int(round(t * 10))
    window = dot_view.DotView(data)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)

    def press(key, modifier=Qt.NoModifier):
        QTest.keyClick(window, key, modifier)

    def at():
        t, part = window._target()
        return t.camera_id, t.tracklet_id, part

    press(Qt.Key_N)
    assert at() == ("a", 1, (0, 99))
    window._time(4.0)
    press(Qt.Key_S)
    assert at() == ("a", 1, (40, 99))
    playhead = window.sheet.playhead
    press(Qt.Key_1)                                       # the nearest slot to the proposal
    assert data.rows()[-1].slot == "u" and (data.rows()[-1].first_frame, data.rows()[-1].last_frame) == (40, 99)
    assert at() == ("a", 1, (40, 99)) and window.sheet.playhead == playhead      # deciding does not move
    press(Qt.Key_N)                                       # on along row s, where the part was
    assert at() == ("a", 2, (200, 299))
    press(Qt.Key_A)
    assert at() == ("a", 2, (200, 299))
    press(Qt.Key_M)                                       # the next slot row with something left
    assert at() == ("b", 1, (0, 99))
    press(Qt.Key_C)                                       # nothing left to check: stays
    assert at() == ("b", 1, (0, 99))
    press(Qt.Key_N)
    assert at() == ("a", 1, (0, 39))
    press(Qt.Key_P)
    assert window.playback.is_playing
    press(Qt.Key_P)
    assert not window.playback.is_playing
    press(Qt.Key_Delete)
    assert data.rows()[-1].kind == "reject" and data.rows()[-1].last_frame == 39
    press(Qt.Key_Z, Qt.ControlModifier)
    assert data.rows()[-1].kind == "assign"
    window.context_menu(data.tracklets["a"][1], window.pos())
    window.grab()
    window.close()


def _switching(data, first, last):
    t = data.tracklets["c"][1]
    t.proposal = Proposal("c", 1, 0, 99, "a", 4.0, 20.0, "alone", "review", "may_switch", first, last, "b")
    return t


@pytest.mark.parametrize("first,last,want", [
    (0, 39, [(0, 39, "b", "edit"), (40, 99, "a", "proposal")]),
    (40, 99, [(0, 39, "a", "proposal"), (40, 99, "b", "edit")]),
    (30, 59, [(0, 29, "a", "proposal"), (30, 59, "b", "edit"), (60, 99, "a", "proposal")]),
    (0, 99, [(0, 99, "b", "edit")]),
])
def test_the_suspect_stretch_is_split_off_and_assigned_as_one_action(first, last, want):
    data = Data([("c", 1, 0, 99, "a", "review")])
    data.group_of = {"a": "g", "b": "g"}
    t = _switching(data, first, last)
    assert data.assign_suspect_stretch(t) == (first, last)
    assert data.segments_of(t) == want
    assert data.suspect_stretch(t) is None and data.assign_suspect_stretch(t) is None
    assert data.undo_last() and data.rows() == [] and not data.undo


def test_the_stretch_is_assigned_across_earlier_splits_and_not_over_a_decision():
    data = Data([("c", 1, 0, 99, "a", "review")])
    data.group_of = {"a": "g", "b": "g"}
    t = _switching(data, 20, 79)
    data.split(t, 50)
    data.add(t, "forbid", "a")                              # a forbid does not settle what it is
    assert data.assign_suspect_stretch(t) == (20, 79)
    assert [s[:3] for s in data.segments_of(t)] == [
        (0, 19, None), (20, 49, "b"), (50, 79, "b"), (80, 99, None)]
    data.undo_last()
    data.decide(t, (50, 99), "reject", None)
    assert data.suspect_stretch(t) is None


def test_the_switch_reason_is_shown_only_on_the_suspect_frames():
    data = Data([("c", 1, 0, 99, "a", "review")])
    data.group_of = {"a": "g", "b": "g"}
    t = _switching(data, 0, 39)
    assert data.check_reason(t, 0, 99) == data.check_reason(t, 39, 60) == "may_switch"
    assert data.check_reason(t, 40, 99) is None


def test_the_review_shows_the_reason_and_w_gives_the_stretch_away(app, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    import app.ui.dot_timeline as dot_timeline
    import app.ui.dot_view as dot_view

    monkeypatch.setattr(dot_view, "FrameService", _NoFrames)
    data = Data([("c", 1, 0, 99, "a", "review")])
    data.groups, data.group_of, data.positions = {"g": ["a", "b"]}, {"a": "g", "b": "g"}, {}
    data.svid_by_cam, data.videos, data.labels = {"c": "v"}, {"c": ""}, {}
    data.frame_at = lambda cam, t: int(round(t * 10))
    t = _switching(data, 0, 39)
    window = dot_view.DotView(data)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    window.go_to(t, (0, 99))
    window.sheet.repaint()
    assert "check: may change dots" in window.selected_box.text() and "assign those frames to b" in window.hint.text()
    QTest.keyClick(window, Qt.Key_W)
    assert data.segments_of(t) == [(0, 39, "b", "edit"), (40, 99, "a", "proposal")]
    assert "check:" not in window.selected_box.text()
    window.sheet.repaint()
