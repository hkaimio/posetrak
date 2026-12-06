# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The groups of the tracklets without a slot (posetrak.markers.unassigned) and what a review does
with them."""

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from app.ui import dot_timeline, dot_view
from app.ui.dot_timeline import FAR, MISSED, DopeSheet, ReviewData, Tracklet
from posetrak.db.db import _SESSION_SCHEMA_SQL
from posetrak.markers import fit
from posetrak.markers.autolabel import SlotPlacement
from posetrak.markers.ranges import Range
from posetrak.markers.review import Proposal, load_edits

from .test_refit import RATE, STATES, TRUE, Clock, Pose, _NoFrames, app, dots  # noqa: F401

SLOTS = {n: SlotPlacement(n, "bone", o, None) for n, o in TRUE.items()}
HELD = np.array([0.10, 0.05, 0.001])        # beside p
SPARE = np.array([0.22, 0.05, 0.00])        # a marker no slot is at, 12 cm from p
AWAY = np.array([0.0, 0.0, 1.2])            # nowhere near the subject


def scene():
    """(camera, id) -> (offset, proposed slot)."""
    out = {}
    for cam in STATES:
        out[cam, 1] = TRUE["p"], "p"
        out[cam, 2] = TRUE["q"], None       # on q, which nobody holds
        out[cam, 4] = SPARE, None           # moves with the bone, near no slot
    out["a", 3] = HELD, None            # near p, which is held; seen by one camera only
    out["a", 5] = AWAY, None
    return out


def listed():
    return {k: (Proposal(*k, 0, 199, slot, 1.0, 0.0, "alone", "high" if slot else "none"), dots(k[0], o, 0, 199))
            for k, (o, slot) in scene().items()}


def refitter(**kw):
    return fit.Refitter(Clock(), STATES, Pose(), listed(), {n: "bone" for n in TRUE}, dict(SLOTS), **kw)


class Data(ReviewData):
    """A review of the scene, with its decisions in an empty session."""

    def __init__(self, ranges=()):
        import sqlite3

        self.conn = sqlite3.connect(":memory:")
        self.conn.executescript(_SESSION_SCHEMA_SQL.read_text(encoding="utf-8"))
        self.conn.execute("PRAGMA foreign_keys=OFF")
        self.trial_id, self.detection_run_id, self.subject_id, self.clock = "t", "d", None, Clock()
        self.tracklets = {}
        for (cam, tid), (p, frames) in listed().items():
            self.tracklets.setdefault(cam, {})[tid] = Tracklet(cam, tid, 0, 199, frames, p)
        self.group_of, self.groups, self.positions = {n: "bone" for n in TRUE}, {"bone": list(TRUE)}, {}
        self.edits, self.undo, self.ranges, self.dismissals = {}, [], list(ranges), []

    def time_of(self, cam, frame):
        return Clock().time_of(cam, frame)

    def group(self):
        self.unassigned = refitter().groups(self.edits_by_key(), self.ranges)
        return {k: g.kind for k, g in self.unassigned.of.items()}


def test_every_tracklet_without_a_slot_is_in_one_group():
    data = Data()
    kinds = data.group()
    assert set(kinds) == {k for k, (_, slot) in scene().items() if slot is None}
    assert {kinds[c, 2] for c in STATES} == {"missed"} and data.unassigned.of["a", 2].slot == "q"
    assert kinds["a", 3] == "near" and data.unassigned.of["a", 3].slot == "p"
    assert {kinds[c, 4] for c in STATES} == {"cluster"}
    assert kinds["a", 5] == "far"
    [cluster] = [c for c in data.unassigned.clusters if ("a", 4) in c.members]
    assert cluster.members == (("a", 4), ("b", 4), ("c", 4)) and cluster.slot == "p"


def test_a_missed_marker_is_walked_and_its_slot_is_the_first_likely_one():
    data = Data()
    data.group()
    walked, at = set(), None
    for _ in range(20):
        at = data.next_part("a", at)
        walked.add((at[0].camera_id, at[0].tracklet_id))
    assert walked == {(c, i) for c in STATES for i in (1, 2)}              # near, cluster and far are not
    missed = data.tracklets["a"][2]
    assert data.section_for(missed) == MISSED and data.likely_slots_of(missed, None)[0] == "q"


def test_far_tracklets_are_marked_in_bulk_and_one_undo_takes_it_back(app):  # noqa: F811
    data = Data()
    data.group()
    sheet = DopeSheet(data)
    assert sheet.collapsed >= {FAR} and ("group", FAR) in sheet._rows
    assert data.mark_far("a") == (1, 0)
    [edit] = load_edits(data.conn, "t", "d")
    assert (edit.tracklet_id, edit.kind, edit.method) == (5, "reject", "bulk")
    assert data.undo_last() and not load_edits(data.conn, "t", "d")


def test_far_tracklets_in_a_score_range_are_not_marked():
    data = Data([Range("r", "B", 0.0, 100.0, "score", None)])
    data.group()
    assert data.mark_far("a") == (0, 1) and not data.undo


def test_a_cluster_is_assigned_as_one_action_placing_the_slot_by_the_tracklet_looked_at():
    data = Data()
    data.group()
    looked = data.tracklets["b"][4]
    n = data.unassigned.of["b", 4].cluster
    assert data.assign_cluster(n, "q", looked) == 3
    assert sorted((e.camera_id, e.slot, e.method) for e in load_edits(data.conn, "t", "d")) == [
        ("a", "q", "bulk"), ("b", "q", "one"), ("c", "q", "bulk")]
    assert data.undo_last() and not load_edits(data.conn, "t", "d")


def test_a_box_and_ctrl_click_select_several_and_delete_marks_the_undecided_at_once(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, data := Data())
    sheet, mine = window.sheet, data.tracklets["a"]
    sheet.collapsed = set()
    data.split(mine[5], 100)
    data.decide(mine[2], (0, 199), "assign", "q")
    window._changed()
    sheet.resize(900, 600)
    sheet.t_left, sheet.px_per_s = -0.5, 20.0
    sheet.grab()
    bar = {(t.tracklet_id, part): rect.center().toPoint() for rect, t, part in sheet._hits}

    def drag(a, b):
        QTest.mousePress(sheet, Qt.LeftButton, Qt.NoModifier, a)
        QTest.mouseMove(sheet, b)
        QTest.mouseRelease(sheet, Qt.LeftButton, Qt.NoModifier, b)
        sheet.grab()

    drag(QPoint(sheet.width() - 5, sheet.height() - 5), QPoint(dot_timeline.LABEL_W + 1, dot_timeline.RULER_H + 1))
    assert set(sheet.marked) == set(bar) and sheet.selection is None and "6 selected, 1 of them" in window.hint.text()
    QTest.mouseClick(sheet, Qt.LeftButton, Qt.ControlModifier, bar[1, (0, 199)])          # out
    QTest.mouseClick(sheet, Qt.LeftButton, Qt.NoModifier, bar[3, (0, 199)])               # a click selects one
    assert not sheet.marked and sheet.selection is mine[3]
    sheet.grab()
    QTest.mouseClick(sheet, Qt.LeftButton, Qt.ControlModifier, bar[5, (100, 199)])        # it joins the one clicked
    QTest.mouseClick(sheet, Qt.LeftButton, Qt.ControlModifier, bar[2, (0, 199)])
    assert set(sheet.marked) == {(3, (0, 199)), (5, (100, 199)), (2, (0, 199))}
    before = len(load_edits(data.conn, "t", "d"))
    QTest.keyClick(window, Qt.Key_Delete)
    new = load_edits(data.conn, "t", "d")[before:]
    assert sorted((e.tracklet_id, e.first_frame, e.kind, e.method) for e in new) == [
        (3, None, "reject", "bulk"), (5, 100, "reject", "bulk")]
    assert "Marked 2" in window.hint.text() and "1 decided already" in window.hint.text() and not sheet.marked
    QTest.keyClick(window, Qt.Key_Z, Qt.ControlModifier)
    assert len(load_edits(data.conn, "t", "d")) == before
    data.ranges = [Range("r", "B", 0.0, 100.0, "score", None)]
    assert data.reject_parts([(mine[3], (0, 199))]) == (0, 0, 1)
    window.unsaved = False
    window.close()


def test_the_rest_of_a_learn_range_is_marked_sparing_proposals_and_partly_decided_ones(app, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QMenu

    window = _window(monkeypatch, data := Data())
    mine = data.tracklets["a"]
    data.split(mine[5], 100)
    data.decide(mine[5], (100, 199), "other", None)          # partly decided: its other part stays open
    span = Range("r", "A", -1.0, 100.0, "learn", None)
    assert not data.rest_parts("a", Range("r", "A", 0.5, 100.0, "learn", None), set())    # not wholly inside
    menu = QMenu()
    sub = window.rest_menu(menu, span)
    [action] = sub.actions()
    assert action.text().startswith("3 tracklets") and action.text().endswith("proposed for a slot")
    before = len(load_edits(data.conn, "t", "d"))
    action.trigger()                                         # 1 is proposed on p
    new = load_edits(data.conn, "t", "d")[before:]
    assert sorted((e.tracklet_id, e.kind, e.method) for e in new) == [(i, "reject", "bulk") for i in (2, 3, 4)]
    assert "Marked 3 as not a marker" in window.hint.text()
    assert data.undo_last() and len(load_edits(data.conn, "t", "d")) == before
    window.unsaved = False
    window.close()


def _window(monkeypatch, data):
    monkeypatch.setattr(dot_view, "FrameService", _NoFrames)
    data.attachment, data.refitter = None, None
    data.positions, data.svid_by_cam, data.videos, data.labels = {}, {c: c for c in STATES}, dict.fromkeys(STATES, ""), {}
    data.frame_at = lambda cam, t: int(round(t * RATE))
    data.progress = lambda: []
    window = dot_view.DotView(data)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    return window


def test_delete_and_u_mark_the_slotless_ones_of_a_camera_without_the_mouse(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, data := Data())
    mine = data.tracklets["a"]
    data.split(mine[5], 100)                                # its second part begins after all the others
    window.go_to(mine[1], (0, 199))
    walk, seen = window.walk, []
    for _ in range(5):
        QTest.keyClick(window, Qt.Key_U)
        seen.append((window.sheet.selection.tracklet_id, window.sheet.chosen_part()[0]))
        assert "Delete: not a marker" in window.hint.text()
        QTest.keyClick(window, Qt.Key_Delete)
        assert window.sheet.selection.tracklet_id == seen[-1][0]            # decide and stay
    assert seen == [(2, 0), (3, 0), (4, 0), (5, 0), (5, 100)] and window.walk == walk and window.camera == "a"
    assert all(e.kind in ("reject", "split") for v in data.edits.values() for e in v)
    QTest.keyClick(window, Qt.Key_U)
    assert "left in this camera" in window.hint.text()
    window.unsaved = False
    window.close()
