# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The dot view of the main application: cameras, zoom, empty outlines, mask filter and the dots that
meet the selected one."""

import dataclasses
import os
import sqlite3

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("cv2")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from app.ui import dot_view  # noqa: E402
from app.ui.dot_timeline import ReviewData, Tracklet  # noqa: E402
from posetrak.db.db import _SESSION_SCHEMA_SQL  # noqa: E402
from posetrak.markers import dotview, fit  # noqa: E402
from posetrak.markers.autolabel import SlotPlacement  # noqa: E402
from posetrak.markers.review import Proposal  # noqa: E402

from .test_refit import RATE, STATES, TRUE, Clock, Pose, dots  # noqa: E402,F401
from .test_refit import app as app  # noqa: E402,F401

SAVED = {n: SlotPlacement(n, "bone", o, None) for n, o in TRUE.items()}
# slot p is seen in frames 0-99 and 200-299 by every camera; frames 100-199 are a gap in camera a
ROWS = [(c, i, slot, first, first + 99) for c in STATES
        for i, slot, first in ((1, "p", 0), (2, "q", 0), (3, "p", 200), (4, "q", 200))
        if not (c == "a" and first == 0 and slot == "p") or True]
GAP = (100, 199)


def _tracklets(skip=()):
    out = {}
    for c, i, slot, first, last in ROWS:
        if (c, i) in skip:
            continue
        out.setdefault(c, {})[i] = Tracklet(
            c, i, first, last, dots(c, TRUE[slot], first, last),
            Proposal(c, i, first, last, slot, 1.0, 5.0, "corroborated", "high"))
    return out


class Frames:
    """A frame service with a grey 1920x1080 picture for every frame."""

    def __init__(self, cameras):
        from types import SimpleNamespace
        self.frame_ready = self.frame_missing = SimpleNamespace(connect=lambda *_: None)
        image = QImage(480, 270, QImage.Format_RGB888)
        image.fill(0x303030)
        from PySide6.QtCore import QBuffer, QByteArray
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QBuffer.WriteOnly)
        image.save(buffer, "JPG")
        self.picture = (bytes(data), 480, 270, 0, 0, 1920, 1080)
        self.regions = []

    def request(self, *_):
        return True

    def is_missing(self, *_):
        return False

    def is_unavailable(self, *_):
        return False

    def get(self, *_):
        return self.picture

    def request_region(self, svid, frame, rect, scale):
        self.regions.append(rect)

    def get_region(self, *_):
        return None

    def shutdown(self):
        pass


class Data(ReviewData):
    def __init__(self, skip=()):
        self.conn = sqlite3.connect(":memory:")
        self.conn.executescript(_SESSION_SCHEMA_SQL.read_text(encoding="utf-8"))
        self.conn.execute("PRAGMA foreign_keys=OFF")
        self.trial_id, self.detection_run_id, self.subject_id, self.clock = "t", "d", None, Clock()
        self.tracklets = _tracklets(skip)
        self.groups, self.group_of = {"bone": ["p", "q"]}, {"p": "bone", "q": "bone"}
        self.positions = {n: tuple(o) for n, o in TRUE.items()}
        self.svid_by_cam, self.videos, self.labels = {c: c for c in STATES}, {c: "" for c in STATES}, {}
        self.attachment = "slots.yaml"
        self.refitter = lambda: fit.Refitter(Clock(), STATES, Pose(), {
            (c, t.tracklet_id): (t.proposal, t.frames) for c, mine in self.tracklets.items() for t in mine.values()},
            {"p": "bone", "q": "bone"}, dict(SAVED))
        self._load_edits()
        self.undo = []
        self.ranges = []

    def time_of(self, cam, frame):
        return frame / RATE

    def frame_at(self, cam, t):
        return int(round(t * RATE))

    def progress(self):
        return []


@pytest.fixture
def view(app, monkeypatch):  # noqa: F811
    monkeypatch.setattr(dot_view, "FrameService", Frames)
    data = Data(skip={("a", 3)})                      # camera a lost p from frame 200: an empty outline
    w = dot_view.DotView(data)
    w.resize(1500, 900)
    w.show()
    yield w
    w.confirm_close = lambda: True
    w.close()


def _wait_refit(w):
    while w.refit_thread is not None:
        QTest.qWait(10)
    w.wait_empties()


def test_all_cameras_are_shown_one_large_and_a_click_switches_without_moving_time(view):
    _wait_refit(view)
    assert set(view.frame.panes) == set(STATES)
    focused = [c for c, p in view.frame.panes.items() if p.focused]
    assert focused == [view.camera]
    other = next(c for c in STATES if c != view.camera)
    big, small = view.frame.panes[view.camera], view.frame.panes[other]
    assert big.width() > 2 * small.width()
    view._time(2.5)
    view.sheet.select(view.data.tracklets[other][1])
    t_before = view.sheet.playhead
    # a click on a small camera makes it the large one; the playhead and the selection stay
    QTest.mouseClick(small, Qt.LeftButton, Qt.NoModifier, QPoint(3, small.height() - 3))
    QTest.qWait(50)
    assert view.camera == other and view.frame.panes[other].focused and view.sheet.playhead == t_before
    assert view.sheet.selection is view.data.tracklets[other][1]
    assert view.frame.panes[other].width() > 2 * view.frame.panes[big.camera].width()
    # every camera keeps its place in the column; the large one's place is held by a marker naming it
    column = [view.frame.side.itemAt(i).widget() for i in range(view.frame.side.count())]
    assert column[list(view.frame.panes).index(other)] is view.frame.here
    assert view.data.labels.get(other, other) in view.frame.here.text()
    assert view.frame.here.minimumSize() == next(iter(view.frame.panes.values())).minimumSize()
    assert [w.camera for w in column if w is not view.frame.here] == [c for c in view.frame.panes if c != other]


def test_zoom_and_pan_in_a_camera_are_kept_while_time_changes_and_z_returns_to_the_whole_frame(view):
    _wait_refit(view)
    pane = view.frame.panes[view.camera]
    assert pane.view is None
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtCore import QPointF
    centre = QPointF(pane.width() / 2, pane.height() / 2)
    for _ in range(3):
        pane.wheelEvent(QWheelEvent(centre, pane.mapToGlobal(centre), QPoint(), QPoint(0, 120), Qt.NoButton,
                                    Qt.NoModifier, Qt.NoScrollPhase, False))
    zoomed = list(pane.view)
    assert zoomed[2] < 1920 * 0.6
    QTest.mousePress(pane, Qt.LeftButton, Qt.NoModifier, QPoint(100, 100))
    QTest.mouseMove(pane, QPoint(160, 130))
    QTest.mouseRelease(pane, Qt.LeftButton, Qt.NoModifier, QPoint(160, 130))
    panned = list(pane.view)
    assert panned[2] == zoomed[2] and (panned[0], panned[1]) != (zoomed[0], zoomed[1])
    view._time(3.0)
    view.step(1)
    assert pane.view == panned                           # kept while time changes
    assert view.frame.panes[view.camera].view == panned
    view.toggle_zoom()                                    # the Z key
    assert pane.view is None


def test_the_large_camera_takes_the_keys_when_the_pointer_enters_but_not_from_the_dope_sheet(app, monkeypatch):  # noqa: F811
    from PySide6.QtGui import QEnterEvent
    from PySide6.QtWidgets import QApplication, QLineEdit, QVBoxLayout, QWidget

    monkeypatch.setattr(dot_view, "FrameService", Frames)
    host = QWidget()                                    # a window with another widget that has the keys, as the tree
    other = QLineEdit(host)
    view = dot_view.DotView(Data())
    lay = QVBoxLayout(host)
    lay.addWidget(other)
    lay.addWidget(view)
    host.resize(1500, 950)
    host.show()
    host.activateWindow()
    QTest.qWaitForWindowActive(host)
    heard = []
    for shortcut in view.shortcuts:
        shortcut.activated.connect(lambda k=shortcut.key().toString(): heard.append(k))
    try:
        _wait_refit(view)
        pane, small = view.frame.panes[view.camera], next(p for c, p in view.frame.panes.items() if c != view.camera)
        pane.set_view(900.0, 500.0, 300.0)
        other.setFocus()
        QApplication.sendEvent(small, QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
        assert QApplication.focusWidget() is other         # a small camera does not take the keys
        QApplication.sendEvent(pane, QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
        assert QApplication.focusWidget() is pane
        QTest.keyClick(pane, Qt.Key_Z)                      # Z without a click first
        assert pane.view is None and heard == ["Z"]
        view.sheet.setFocus()
        QApplication.sendEvent(pane, QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
        assert QApplication.focusWidget() is view.sheet     # the dope sheet keeps the keys
        for key, modifier in ((Qt.Key_A, Qt.NoModifier), (Qt.Key_O, Qt.NoModifier), (Qt.Key_Delete, Qt.NoModifier),
                              (Qt.Key_Z, Qt.ControlModifier)):
            QTest.keyClick(view.sheet, key, modifier)
        assert heard == ["Z", "A", "O", "Del", "Ctrl+Z"]
    finally:
        view.confirm_close = lambda: True
        view.shutdown()
        host.close()


def test_follow_selection_is_a_toggle_and_zoom_is_not_lost_without_it(view):
    _wait_refit(view)
    t = view.data.tracklets[view.camera][1]
    view.go_to(t, (0, 99))
    pane = view.frame.panes[view.camera]
    assert pane.view is None
    view.follow_box.setChecked(True)
    got = view.frame.panes[view.camera]._geometry(view.frame.panes[view.camera]._frame())
    x, y = t.frames[view.data.frame_at(view.camera, view.sheet.playhead)]
    assert abs(got[0] - x) < 1e-6 and abs(got[1] - y) < 1e-6 and got[2] < 1920
    view.follow_box.setChecked(False)
    assert pane.view is None


def test_a_dot_the_detection_missed_is_found_through_its_empty_outline(view):
    _wait_refit(view)
    cam = "a"
    view.camera_box.setCurrentIndex(view.camera_box.findData(cam))
    spans = [s for s in view.aids.empties(cam) if s.slot == "p"]
    assert spans, "slot p should be expected in camera a where its tracklet is missing"
    span = max(spans, key=lambda s: s.last_frame - s.first_frame)
    assert span.first_frame <= 200 <= span.last_frame
    assert view.sheet.empties == view.aids.empties(cam)
    # draw, then click the outline on the p row
    view.sheet.repaint()
    rect, found = next((r, s) for r, s in view.sheet._empty_hits if s.slot == "p" and s.first_frame <= 250 <= s.last_frame)
    QTest.mouseClick(view.sheet, Qt.LeftButton, Qt.NoModifier, rect.center().toPoint())
    frame = view.data.frame_at(cam, view.sheet.playhead)
    assert found.first_frame <= frame <= found.last_frame
    assert "should be seen here" in view.hint.text()
    pane = view.frame.panes[cam]
    where = dict(view.aids.empty_at(cam, frame))["p"]
    truth = dots(cam, TRUE["p"], frame, frame)[frame]                # where the missed dot really is
    assert np.hypot(where[0] - truth[0], where[1] - truth[1]) < 1.0
    assert pane.looking[0] == "p" and pane.view[:2] == list(where)   # the view is on the expected place
    pane.repaint()
    assert any(slot == "p" for _, slot in pane._outlines)


def test_no_outline_where_a_tracklet_is_on_the_slot(view):
    _wait_refit(view)
    spans = view.aids.empties("b")
    assert not [s for s in spans if s.first_frame < 99 and s.slot in "pq" and s.last_frame < 99]
    # deciding a tracklet onto another slot leaves its old slot empty over the tracklet's frames
    t = view.data.tracklets["b"][1]
    view.data.decide(t, (0, 99), "reject", None)
    view.aids.invalidate()
    view.wait_empties()
    assert any(s.slot == "p" and s.first_frame <= 50 <= s.last_frame for s in view.aids.empties("b"))


def test_the_dots_that_meet_the_selected_one_are_marked_in_other_cameras(view):
    _wait_refit(view)
    t = view.data.tracklets["b"][1]
    view.camera_box.setCurrentIndex(view.camera_box.findData("b"))
    view.go_to(t, (0, 99))
    frame = view.data.frame_at("b", view.sheet.playhead)
    met = view.aids.meets(t, frame, "b")
    assert ("a", 1) in met and ("c", 1) in met            # the same slot in the other cameras
    assert ("a", 2) not in met and ("c", 2) not in met    # another slot does not meet it
    assert view.frame.panes["a"].meeting == met


def test_meeting_needs_the_rays_to_meet():
    far = {"b": [(7, (100.0, 100.0))]}
    xy = dots("a", TRUE["p"], 10, 10)[10]
    assert dotview.meeting(("a", xy), far, STATES) == {}
    near = {"b": [(7, dots("b", TRUE["p"], 10, 10)[10])]}
    assert dotview.meeting(("a", xy), near, STATES) == {("b", 7): 2}


def test_a_third_camera_on_the_same_point_makes_the_meeting_strong_and_one_off_it_does_not():
    xy = dots("a", TRUE["p"], 10, 10)[10]
    others = {"b": [(7, dots("b", TRUE["p"], 10, 10)[10])], "c": [(8, dots("c", TRUE["p"], 10, 10)[10])]}
    assert dotview.meeting(("a", xy), others, STATES) == {("b", 7): 3, ("c", 8): 3}
    # a dot of c on the ray of a but not of b's view of the point: b's stays a weak hint
    stray = dict(others, c=[(8, dots("c", TRUE["q"], 10, 10)[10])])
    assert dotview.meeting(("a", xy), stray, STATES).get(("b", 7)) == 2


def test_a_point_behind_a_camera_is_not_a_meeting():
    xy = dots("a", TRUE["p"], 10, 10)[10]
    other = {"b": [(7, dots("b", TRUE["p"], 10, 10)[10])]}
    flipped = dict(STATES)
    flipped["b"] = dataclasses.replace(STATES["b"], R=-STATES["b"].R, t=-STATES["b"].t)   # looks away
    assert dotview.meeting(("a", xy), other, flipped) == {}


def test_the_mask_filter_shows_the_dots_on_or_off_the_mask(view):
    _wait_refit(view)

    class Masks:
        def contains(self, svid, frame, x, y):
            return x < 960                                # the left half of the picture is the subject

    view.aids._masks = Masks()
    view.aids._mask_key = None
    view.aids._flags = None
    assert all(view.aids.on_mask(t) is None for t in view.data.tracklets["b"].values())   # not known yet
    assert view.aids.compute_flags(view.aids.wanted_flags())
    on = {t.tracklet_id: view.aids.on_mask(t) for t in view.data.tracklets["b"].values()}
    assert set(on.values()) == {True, False}
    view.mask_box.setEnabled(True)
    view.mask_box.setCurrentIndex(1)
    shown = [t for t in view.data.tracklets["b"].values() if view.sheet.keep(t)]
    assert shown and all(view.aids.on_mask(t) for t in shown)
    view.mask_box.setCurrentIndex(2)
    assert all(not view.aids.on_mask(t) for t in view.data.tracklets["b"].values() if view.sheet.keep(t))
    view.mask_box.setCurrentIndex(0)
    assert view.sheet.keep is None and view.frame.keep is None


def test_each_mask_is_read_once_for_all_the_tracklets_that_sample_it():
    reads = []

    class Masks:
        def contains(self, svid, frame, x, y):
            reads.append((svid, frame))
            return x < 10

    # 40 tracklets over the same frames, the frames visited in an order that would thrash a small cache
    wanted = {k: ("v", {f: (5.0 if k % 2 else 50.0, 0.0) for f in range(0, 600, 6)}) for k in range(40)}
    seen = []
    flags = dotview.mask_flags_all(Masks(), wanted, lambda d, n: seen.append((d, n)))
    assert flags == {k: bool(k % 2) for k in range(40)}
    assert len(reads) == 40 * 100 and len(set(reads)) == 100
    # decoding happens per frame: sorted visits mean each frame's 40 lookups are adjacent
    assert [r for i, r in enumerate(reads) if i % 40 == 0] == sorted(set(reads))
    assert seen[-1] == (100, 100)
    assert flags == {k: dotview.mask_flags(Masks(), "v", f) for k, (_, f) in wanted.items()}
    assert dotview.mask_flags_all(Masks(), wanted, cancelled=lambda: True) is None


def test_a_tracklet_is_on_the_mask_from_the_share_of_its_frames_and_the_share_is_changeable(view):
    _wait_refit(view)
    t = next(iter(view.data.tracklets["b"].values()))
    view.aids._flags = {(t.camera_id, t.tracklet_id): (1, 3)}      # on the mask in a third of its frames
    view.aids.mask_share = 0.7
    assert view.aids.on_mask(t) is False
    view.share_box.setValue(33)                                   # the bokken's setting
    assert view.aids.on_mask(t) is True
    assert dotview.on_mask((1, 3), 0.5) is False and dotview.on_mask(None) is None


def test_flags_unknown_without_mask_and_unknown_dots_are_shown():
    class Masks:
        def contains(self, svid, frame, x, y):
            return None

    assert dotview.mask_flags_all(Masks(), {1: ("v", {0: (1.0, 1.0)})}) == {1: None}


def test_painting_with_the_filter_does_not_read_masks(view):
    _wait_refit(view)

    class Masks:
        def contains(self, *a):
            raise AssertionError("a mask was read on the GUI thread")

    view.aids._masks, view.aids._mask_key, view.aids._flags = Masks(), None, None
    view.mask_box.setEnabled(True)
    view.mask_box.setCurrentIndex(1)
    view.mask_thread.cancel() if view.mask_thread else None
    view.frame.panes["b"].repaint()
    view.sheet.repaint()
    view.shutdown()


def test_empty_spans_ignore_short_stretches_and_slots_not_in_view():
    r = fit.Refitter(Clock(), STATES, Pose(), {}, {"p": "bone"}, dict(SAVED))
    frames = list(range(0, 300))
    table = fit._Table(r.pose, r.states, r.names, r.sync, r.clock.svid_by_cam, {"a": set(frames)})
    table.place(SAVED)
    held = {"p": set(range(0, 100)) | set(range(103, 300))}          # a hole of three frames
    assert dotview.empty_spans(table, "a", ["p"], frames, held, (1920, 1080)) == []
    held = {"p": set(range(0, 100))}
    spans = dotview.empty_spans(table, "a", ["p"], frames, held, (1920, 1080))
    assert [(s.first_frame, s.last_frame) for s in spans] == [(100, 299)]
    assert dotview.empty_spans(table, "a", ["p"], frames, {}, (10, 10)) == []            # nothing on a tiny image


def test_selected_bar_has_a_border_colour_no_bar_state_uses(view):
    from PySide6.QtGui import QColor

    from app.ui.dot_timeline import EDIT_COLOUR, PROPOSAL_COLOURS, SELECTION_COLOUR
    _wait_refit(view)
    view.camera_box.setCurrentIndex(view.camera_box.findData("b"))
    t = view.data.tracklets["b"][1]
    view.data.decide(t, (0, 99), "assign", "p")                 # a decided bar has a white border
    view.sheet.select(t)
    image = view.sheet.grab().toImage()
    rect = next(r for r, tr, _ in view.sheet._hits if tr is t)
    assert QColor(image.pixel(int(rect.left()) + 1, int(rect.center().y()))).name() == SELECTION_COLOUR
    assert SELECTION_COLOUR not in {EDIT_COLOUR, "#ffffff", "#ffe040", *PROPOSAL_COLOURS.values()}


def test_a_gap_is_expected_where_the_last_seen_dot_moved_with_the_pose_and_far_from_it_where_predicted():
    r = fit.Refitter(Clock(), STATES, Pose(), {}, {"p": "bone"}, dict(SAVED))
    frames = list(range(0, 300))
    table = fit._Table(r.pose, r.states, r.names, r.sync, r.clock.svid_by_cam, {"a": set(frames)})
    table.place(SAVED)
    held = {"p": set(range(0, 100))}
    plain = dotview.empty_spans(table, "a", ["p"], frames, held, (1920, 1080))[0]
    seen = dots("a", TRUE["p"], 0, 99)
    shifted = {f: (x + 20.0, y) for f, (x, y) in seen.items()}      # the real dot is 20 px off the prediction
    fs = sorted(shifted)
    span = dotview.empty_spans(table, "a", ["p"], frames, held, (1920, 1080), seen={"p": (fs, [shifted[f] for f in fs])})[0]
    near, far = 101, 290
    assert abs(span.pixels[near][0] - plain.pixels[near][0] - 20.0) < 1.0
    assert abs(span.pixels[far][0] - plain.pixels[far][0]) < 5.0      # most of the offset has faded


def test_dragging_in_the_ruler_scrubs_and_shift_drag_makes_a_range(view):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    from app.ui.dot_timeline import LABEL_W
    _wait_refit(view)
    sheet = view.sheet

    def mouse(kind, x, mods=Qt.NoModifier, button=Qt.LeftButton):
        pos = QPointF(x, 5)
        e = QMouseEvent(kind, pos, sheet.mapToGlobal(pos), button, button, mods)
        {QEvent.MouseButtonPress: sheet.mousePressEvent, QEvent.MouseMove: sheet.mouseMoveEvent,
         QEvent.MouseButtonRelease: sheet.mouseReleaseEvent}[kind](e)

    mouse(QEvent.MouseButtonPress, LABEL_W + 100)
    mouse(QEvent.MouseMove, LABEL_W + 300)
    assert abs(sheet.playhead - sheet.t_of(LABEL_W + 300)) < 1e-6
    mouse(QEvent.MouseButtonRelease, LABEL_W + 300)
    assert sheet._drag is None
    mouse(QEvent.MouseButtonPress, LABEL_W + 100, Qt.ShiftModifier)    # not released: that opens a dialog
    mouse(QEvent.MouseMove, LABEL_W + 300, Qt.ShiftModifier)
    assert sheet._drag is not None and not sheet._scrub
    sheet._drag = None


def test_ctrl_wheel_zooms_around_the_playhead_and_the_scrollbar_follows(view):
    _wait_refit(view)
    sheet = view.sheet
    sheet.px_per_s, sheet.t_left = 300.0, sheet.extent[0]          # the window is narrower than the data
    view._time(sheet.extent[0] + 1.0)
    x = sheet.x_of(sheet.playhead)
    sheet.zoom(0.8)
    assert abs(sheet.x_of(sheet.playhead) - x) < 1.0
    assert sheet.px_per_s > 40.0
    assert view.hscroll.pageStep() == int(sheet.visible_span() * 1000)
    sheet.zoom_fit()
    assert abs(sheet.visible_span() - (sheet.extent[1] - sheet.extent[0])) < 1e-6 or sheet.px_per_s == 400.0
    view.hscroll.setValue(10)
    assert abs(sheet.t_left - (sheet.extent[0] + 0.01)) < 1e-6 or view.hscroll.maximum() == 0


def test_changing_camera_keeps_the_time_window_unless_it_would_show_nothing(view):
    _wait_refit(view)
    sheet = view.sheet
    other = next(c for c in view.data.tracklets if c != view.camera)
    sheet.px_per_s, sheet.t_left = 300.0, sheet.extent[0] + 1.0
    view._time(sheet.t_left + 0.2)
    left, playhead = sheet.t_left, sheet.playhead
    view.camera_box.setCurrentIndex(view.camera_box.findData(other))
    assert (sheet.t_left, sheet.px_per_s, sheet.playhead) == (left, 300.0, playhead)
    for t_left in (-100.0, 100.0):              # wholly before and wholly after the camera's time
        sheet.t_left = t_left
        sheet.set_camera(other)
        assert sheet.t_left < sheet.extent[1] and sheet.t_left + sheet.visible_span() > sheet.extent[0]


def test_play_steps_and_the_time_label_follow_the_playhead(view):
    _wait_refit(view)
    heard = []
    view.time_changed.connect(heard.append)
    view._time(1.0)
    frame = view.data.frame_at(view.camera, 1.0)
    assert view.time_label.text() == f"1.000 s · frame {frame}"
    view.step(10)
    assert heard[-1] == view.sheet.playhead and view.sheet.playhead > 1.0
    before = view.sheet.playhead
    view.play_btn.click()
    assert view.play_btn.text() == dot_view.PAUSE_TEXT and view.playback.is_playing
    QTest.qWait(200)
    assert view.sheet.playhead > before
    view.play_btn.click()
    assert not view.playback.is_playing and view.play_btn.text() == dot_view.PLAY_TEXT
    stopped = view.sheet.playhead
    QTest.qWait(100)
    assert view.sheet.playhead == stopped


def test_the_shared_zoom_keeps_the_anchor_in_place_and_stays_inside_the_limits():
    from app.ui.timeline_nav import fmt_time, zoomed_window
    start, end = zoomed_window(10.0, 20.0, 0.0, 100.0, 12.0, 0.5, 1.0)
    assert (end - start) == 5.0 and abs((12.0 - start) / 5.0 - 0.2) < 1e-9
    assert zoomed_window(10.0, 20.0, 0.0, 25.0, 12.0, 5.0, 1.0) == (0.0, 25.0)
    assert zoomed_window(0.0, 2.0, 0.0, 100.0, 1.0, 0.01, 1.0)[1] - zoomed_window(0.0, 2.0, 0.0, 100.0, 1.0, 0.01, 1.0)[0] == 1.0
    assert fmt_time(1.5) == "1.500 s" and fmt_time(None) == "—"


def test_the_host_follows_the_dot_view_playhead_and_the_dot_view_starts_where_the_host_was(app, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QWidget
    monkeypatch.setattr(dot_view, "FrameService", Frames)
    monkeypatch.setattr(dot_view, "dot_runs", lambda *_: [("t", "d", 1, "Dots 1 · 0–10 s · 1 proposals")])
    monkeypatch.setattr(dot_view, "data_for", lambda *_: Data())

    class Own(QWidget):
        _current_t = 1.5
        sought = None

        def seek(self, t):
            self.sought = t

    own = Own()
    switch = dot_view.DotSwitch(None, "capture", own, "Person tracks")
    heard = []
    switch.time_changed.connect(heard.append)
    try:
        assert switch.show_dots(True)
        assert abs(switch.view.sheet.playhead - 1.5) < 1e-9          # starts where the host's frame was
        assert switch.view.showing.parentWidget() is switch          # "Showing" is in the bar above the view
        switch.view.step(5)
        assert heard and heard[-1] == switch.view.sheet.playhead      # the host's panels follow the playhead
        switch.show_dots(False)
        assert switch.view.showing.isHidden()
        assert own.sought == switch.view.sheet.playhead and heard[-1] == own.sought
    finally:
        switch.view.confirm_close = lambda: True
        switch.shutdown()


def test_the_time_maps_are_prepared_when_the_view_opens_with_progress(app, monkeypatch):  # noqa: F811
    monkeypatch.setattr(dot_view, "FrameService", Frames)
    data, asked, seen = Data(), [], []
    monkeypatch.setattr(data, "frame_at", lambda cam, t: asked.append(cam) or 0)
    dot_view.warm_clock(data, lambda done, total: seen.append((done, total)))
    assert sorted(asked) == sorted(data.tracklets)               # every camera's clock was used once
    assert seen[0] == (0, len(data.tracklets)) and seen[-1] == (len(data.tracklets), len(data.tracklets))


def test_selecting_a_bar_centres_a_zoomed_crop_on_the_dot_only_when_it_is_not_in_view(view):
    _wait_refit(view)
    pane = view.frame.panes[view.camera]
    tr = view.data.tracklets[view.camera][2]
    view._time(1.0)
    xy = dot_view.nearest_position(tr, view.data.frame_at(view.camera, 1.0))
    pane.set_view(xy[0] + 800, xy[1], 300.0)              # zoomed, the dot far outside the crop
    view.sheet.select(tr)
    assert pane.view[2] == 300.0 and abs(pane.view[0] - xy[0]) < 1 and abs(pane.view[1] - xy[1]) < 1
    pane.set_view(xy[0] + 20, xy[1] + 10, 300.0)          # the dot inside the crop: the crop stays
    view.sheet.select(None)
    view.sheet.select(tr)
    assert pane.view == [xy[0] + 20, xy[1] + 10, 300.0]


def test_reveal_right_after_a_focus_change_does_not_centre_the_view_on_the_frame(view):
    _wait_refit(view)
    cams = list(view.frame.panes)
    other = next(c for c in cams if c != view.camera)
    tr = view.data.tracklets[view.camera][2]
    view._time(1.0)
    xy = dot_view.nearest_position(tr, view.data.frame_at(view.camera, 1.0))
    pane = view.frame.panes[view.camera]
    pane.set_view(xy[0] + 800, xy[1], 300.0)
    view.frame.set_focus(other)                           # the panes change layout; sizes are stale
    view.frame.set_focus(view.camera)
    view.frame.reveal(view.camera, 1.0, tr)
    assert pane.view[2] == 300.0 and abs(pane.view[0] - xy[0]) < 1 and abs(pane.view[1] - xy[1]) < 1


def test_a_pane_without_a_size_or_a_view_larger_than_the_frame_is_never_moved(view):
    _wait_refit(view)
    pane = view.frame.panes[view.camera]
    pane.set_view(500.0, 400.0, 300.0)
    pane.setMinimumSize(0, 0)
    pane.resize(0, 0)
    assert pane.ensure_visible((1500.0, 900.0)) is False and pane.view == [500.0, 400.0, 300.0]
    pane.resize(200, 20000)                               # taller than the frame: kept, not centred
    pane.view = [500.0, 400.0, 300.0]
    pane.ensure_visible((1500.0, 900.0))
    assert pane.view == [500.0, 400.0, 300.0]


def test_panning_stops_at_the_frame_edge_with_the_zoom_unchanged(view):
    pane = view.frame.panes[view.camera]
    pane.resize(400, 225)
    pane.set_view(200.0, 150.0, 400.0)
    QTest.mousePress(pane, Qt.LeftButton, Qt.NoModifier, QPoint(200, 100))
    for x in range(200, 2000, 100):                        # drag far to the right: the view moves left
        QTest.mouseMove(pane, QPoint(x, 100))
        pane.mouseMoveEvent(type("E", (), {"buttons": lambda s: Qt.LeftButton, "position": lambda s, x=x: QPointF(x, 100)})())
    QTest.mouseRelease(pane, Qt.LeftButton, Qt.NoModifier, QPoint(2000, 100))
    cx, cy, across = pane.view
    assert across == 400.0
    assert cx - across / 2 >= -0.15 * across - 1e-6        # at most the pan margin beyond the left edge


def test_play_shows_a_time_only_when_every_cameras_frame_for_it_has_arrived(app, monkeypatch):  # noqa: F811
    """Frames decoded late make playback wait for them instead of showing cameras that are still decoding."""
    from PySide6.QtCore import QObject, QTimer, Signal

    class Late(Frames, QObject):
        frame_ready, frame_missing = Signal(str, int), Signal(str, int)

        def __init__(self, cameras):
            QObject.__init__(self)
            Frames.__init__(self, cameras)
            del self.frame_ready, self.frame_missing          # the Frames stand-ins, for the class's signals
            self.held = set()

        def request(self, svid, frame):
            if (svid, frame) in self.held:
                return True
            QTimer.singleShot(25, lambda: (self.held.add((svid, frame)), self.frame_ready.emit(svid, frame)))
            return False

        def get(self, svid, frame):
            return self.picture if (svid, frame) in self.held else None

    monkeypatch.setattr(dot_view, "FrameService", Late)
    w = dot_view.DotView(Data())
    w.resize(1500, 900)
    w.show()
    _wait_refit(w)
    shown = []

    def check(t):
        shown.append(t)
        assert all(w.service.get(w.data.svid_by_cam[c], w.data.frame_at(c, t)) is not None for c in w.frame.panes)

    w.time_changed.connect(check)
    w.toggle_play_on()
    QTest.qWait(600)
    w.toggle_play_on()
    assert len(shown) >= 5 and shown == sorted(shown)
    assert not w.playback.is_playing and w.play_btn.text() == dot_view.PLAY_TEXT
    w.confirm_close = lambda: True
    w.close()


def test_the_layout_is_chosen_remembered_and_the_sheet_can_be_in_a_window_of_its_own(view, tmp_path):
    from PySide6.QtWidgets import QSplitter
    _wait_refit(view)

    def split():
        return next(s for s in view.findChildren(QSplitter) if s.isAncestorOf(view.frame))

    assert view.layout_box.currentData() == dot_view.LAYOUT_SIDE            # the default: the sheet left of the cameras
    assert split().orientation() == Qt.Horizontal and view.strip.isVisible()
    assert view.sheet.mapTo(view, QPoint(0, 0)).x() < view.frame.mapTo(view, QPoint(0, 0)).x()
    assert view.strip.width() >= view.width() - 2                     # the timeline spans both
    view.strip.mousePressEvent(type("E", (), {"button": lambda s: Qt.LeftButton, "position": lambda s: QPointF(300, 5)})())
    assert abs(view.sheet.playhead - view.strip.t_of(300)) < 1e-6   # a click in the strip moves the playhead
    view.layout_box.setCurrentIndex(view.layout_box.findData(dot_view.LAYOUT_STACKED))
    assert split().orientation() == Qt.Vertical and not view.strip.isVisible()
    assert view.transport.isVisible() and view.sheet.isVisible()
    assert view.frame.y() + view.frame.height() <= view.transport.mapTo(view, QPoint(0, 0)).y()   # play controls below the cameras
    view.layout_box.setCurrentIndex(view.layout_box.findData(dot_view.LAYOUT_WINDOW))
    win = view.sheet_window
    assert win is not None and win.isVisible() and view.sheet.window() is win and view.strip.isVisible()
    assert dot_view._settings().value(dot_view.LAYOUT_KEY) == dot_view.LAYOUT_WINDOW
    win.close()                                                           # closing the window docks the sheet again
    assert view.layout_box.currentData() == dot_view.LAYOUT_STACKED and view.sheet.window() is view.window()
    assert view.sheet_window is None


def test_a_decision_does_not_wait_for_the_outlines_which_follow_in_a_worker(view):
    import threading
    _wait_refit(view)
    before = list(view.aids.empties("b"))
    release, entered = threading.Event(), threading.Event()
    real = view.aids.run_job

    def slow(cam, job):
        entered.set()
        release.wait(10)
        return real(cam, job)

    view.aids.run_job = slow
    view.data.decide(view.data.tracklets["b"][1], (0, 99), "reject", None)
    view._changed()                                    # returns at once: the stretches shown are the old ones
    assert view.empties_thread is not None and view.aids.stale()
    assert view.aids.empties("b") == before
    view.frame.panes[view.camera].repaint()            # painting does not compute them either
    assert view.empties_thread is not None
    release.set()
    view.wait_empties()
    assert not view.aids.stale() and any(s.slot == "p" and s.first_frame <= 50 <= s.last_frame for s in view.aids.empties("b"))


def test_the_width_decoded_while_playing_follows_the_panes_within_the_floor_and_the_cap():
    assert dot_view.play_width([]) == dot_view.PLAY_WIDTH                     # nothing shown yet: the person view's width
    assert dot_view.play_width([300, 700]) == dot_view.PLAY_WIDTH             # small panes: the floor
    assert dot_view.play_width([300, 1446]) == 1446                           # the widest pane, one picture pixel per widget pixel
    assert dot_view.play_width([9000]) == dot_view.PLAY_WIDTH_MAX             # a deep zoom asks for no more than playback can decode


def test_a_pane_wants_the_width_that_shows_what_it_draws_pixel_for_pixel(view):
    pane = view.frame.panes[view.camera]
    pane.resize(600, 400)
    assert pane.wanted_width() == 600                                         # the whole 1920 px frame across 600 px
    pane.set_view(960.0, 540.0, 480.0)                                        # a quarter of the frame across the pane
    assert pane.wanted_width() == 2400


def test_playing_decodes_narrower_images_and_pausing_asks_again_for_the_whole_resolution(app, monkeypatch):  # noqa: F811
    class Narrowing(Frames):
        def __init__(self, cameras):
            super().__init__(cameras)
            self.widths, self.requested = [], []

        def set_max_width(self, width):
            self.widths.append(width)

        def request(self, svid, frame):
            self.requested.append((self.widths[-1] if self.widths else None, frame))
            return True

    monkeypatch.setattr(dot_view, "FrameService", Narrowing)
    w = dot_view.DotView(Data())
    w.resize(1500, 900)
    w.show()
    _wait_refit(w)
    service = w.service
    w._time(1.0)
    service.widths.clear()
    service.requested.clear()
    w.toggle_play_on()
    QTest.qWait(150)
    assert service.widths and all(dot_view.PLAY_WIDTH <= x <= dot_view.PLAY_WIDTH_MAX for x in service.widths)
    w.toggle_play_on()
    assert service.widths[-1] is None                                          # whole frames again
    shown = w.data.frame_at(w.camera, w.sheet.playhead)
    assert service.requested[-1] == (None, shown)                              # the time shown is asked for after the limit is lifted
    assert not w.frame.playing
    w.confirm_close = lambda: True
    w.close()


def _drawn(view, cam, frame):
    pane = view.frame.panes[cam]
    view.sheet.playhead = view.data.time_of(cam, frame)
    view.frame.show_at(cam, view.sheet.playhead, None)
    pane.repaint()
    return {t.tracklet_id for _, t in pane._rings}, {s for _, s in pane._outlines}


def test_the_camera_views_follow_the_shown_subjects(view, monkeypatch):
    _wait_refit(view)
    assert _drawn(view, "b", 50)[0] == {1, 2}
    monkeypatch.setattr(view.data, "visible", lambda slot: slot != "q")     # the subject owning q is deselected
    view.frame.refresh()
    assert _drawn(view, "b", 50)[0] == {1}
    # empty outlines of the hidden subject's slots go too
    assert all(s != "q" for s in _drawn(view, "a", 250)[1])


def test_show_unassigned_hides_the_rings_of_dots_without_a_slot_as_well_as_the_sheet_rows(view):
    _wait_refit(view)
    view.data.decide(view.data.tracklets["b"][1], (0, 99), "reject", None)   # tracklet 1 of b is now not a marker
    assert _drawn(view, "b", 50)[0] == {1, 2}
    next(b for b in view.findChildren(dot_view.QCheckBox) if b.text() == "show unassigned").setChecked(False)
    assert _drawn(view, "b", 50)[0] == {2}
    assert not view.sheet.show_none and not view.frame.panes["b"].show_none


def test_predicted_places_can_be_hidden_and_the_choice_is_remembered(view):
    _wait_refit(view)
    assert _drawn(view, "a", 250)[1] == {"p"} and view.empties_box.isChecked()
    view.empties_box.setChecked(False)
    assert _drawn(view, "a", 250)[1] == set()
    view.sheet.repaint()
    assert not view.sheet._empty_hits
    assert str(dot_view._settings().value(dot_view.EMPTIES_KEY)).lower() == "false"
    view.empties_box.setChecked(True)
    assert _drawn(view, "a", 250)[1] == {"p"}


def _choose(view, name, source):
    """Pick a source in "Showing" without the thread that reads a run."""
    view.showing_box.blockSignals(True)
    view.showing_box.addItem(name, source)
    view.showing_box.setCurrentIndex(view.showing_box.count() - 1)
    view.showing_box.blockSignals(False)


def test_a_tracking_run_shows_what_it_assigned_and_where_a_decision_differs(view):
    from app.ui.dot_timeline import DISAGREE_COLOUR, RUN_COLOUR
    from posetrak.markers.dot_outcomes import RunOutcomes

    _wait_refit(view)
    cam = view.camera
    agreed, unnamed = view.data.tracklets[cam][1], view.data.tracklets[cam][2]
    unnamed.proposal = dataclasses.replace(unnamed.proposal, slot=None, confidence="none")
    view.data.decide(agreed, (0, 99), "assign", "p")                 # the person says p, the run says q
    label = view.data.labels.get(cam, cam)
    rows = {(label, 1): [("assigned", 1, 1.0, "", f, 0) for f in range(100)],
            (label, 2): [("assigned", 0, 1.0, "", f, 0) for f in range(10, 100)]}
    view.sheet.collapsed.clear()
    _choose(view, "Tracking run mine", ("run", "r"))
    view.run_outcomes = RunOutcomes(["p", "q"], rows, {0: None}, {0: 9.21}, True)
    view._show_source()

    assert view.sheet._lane_of[2, 0][0] == "p" and view.sheet._lane_of[1, 0][0] == "q"
    view.go_to(agreed, (0, 99), at_frame=5)
    view.sheet.resize(900, 600)
    image = view.sheet.grab().toImage()
    seen = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    assert RUN_COLOUR in seen and DISAGREE_COLOUR in seen
    _drawn(view, cam, 5)
    assert view.frame.panes[cam].drawn[1] == ("R q", "H p") and view.frame.panes[cam].drawn[2] == ("R p", None)
    assert view.sheet.drawn[1, 0].startswith("R")
    assert view.sheet.source_label == "Showing: Tracking run mine"
    view.go_to(agreed, (0, 99), at_frame=5)
    said = view.selected_box.text()
    assert "R: q · H: p" in said and "R: assigned 100 %" in said and "H: decided p" in said and "P: p (high)" in said
    assert not view.empties_box.isEnabled() and _drawn(view, "a", 250)[1] == set()

    # assigned on 9 of 100 steps: no slot, with the share in the box; on 10 of 100 it has the run's slot
    for assigned, slot in ((9, "D no slot"), (10, "R p")):
        rows[label, 2] = [("assigned", 0, 1.0, "", f, 0) for f in range(assigned)]
        rows[label, 2] += [("outside_gate", 0, 20.0, "", f, 0) for f in range(assigned, 100)]
        view.run_outcomes = RunOutcomes(["p", "q"], rows, {0: None}, {0: 9.21}, True)
        view._show_source()
        view.go_to(unnamed, (100, 199), at_frame=105)
        _drawn(view, cam, 5)
        assert view.frame.panes[cam].drawn[2][0] == slot
        assert f"assigned {assigned} %" in "\n".join(view.sheet.model.facts(unnamed, 5))

    view.run_outcomes = RunOutcomes(["p", "q"], {}, {}, {}, False)
    view._show_source()
    _drawn(view, cam, 5)
    assert view.frame.panes[cam].drawn[1] == ("D no slot", None)      # never the proposal in its place
    assert "not recorded by this run" in view.selected_box.text() and view.sheet.model.unavailable
    view.showing_box.setCurrentIndex(0)
    _drawn(view, cam, 5)
    assert view.frame.panes[cam].drawn[1] == ("H p", None) and view.frame.panes[cam].drawn[2] == ("D no slot", None)
    assert view.selected_box.text().startswith("Showing: Proposals and decisions\n")
    assert view.empties_box.isEnabled()


class Many(Data):
    """Eight tracklets per camera, so that twenty can be sampled."""

    def __init__(self):
        super().__init__()
        self.tracklets = {c: {i: Tracklet(c, i, 100 * (i - 1), 100 * i - 1,
                                          dots(c, TRUE["p" if i % 2 else "q"], 100 * (i - 1), 100 * i - 1),
                                          Proposal(c, i, 100 * (i - 1), 100 * i - 1, "p" if i % 2 else "q", 1.0, 5.0,
                                                   "corroborated", "high")) for i in range(1, 9)} for c in STATES}


def test_every_view_says_the_same_of_twenty_tracklets_for_every_source(app, monkeypatch):  # noqa: F811
    from posetrak.markers.dot_outcomes import RunOutcomes

    monkeypatch.setattr(dot_view, "FrameService", Frames)
    data = Many()
    view = dot_view.DotView(data)
    view.resize(1500, 900)
    view.show()
    _wait_refit(view)
    sample = [(c, i) for c in STATES for i in range(1, 9)][:20]
    assert len(sample) == 20
    rows = {}
    for n, (cam, i) in enumerate(sample):
        t = data.tracklets[cam][i]
        if n % 3 == 0:                                    # decided; the run and the truth set may say otherwise
            data.decide(t, (t.first_frame, t.last_frame), "assign", "q")
        if n % 4:                                          # the run: p or q, or nothing for every fourth
            rows[cam, i] = [("assigned", n % 2, 1.0, "", f, 0) for f in range(t.first_frame, t.last_frame + 1)]
    conn = data.conn
    conn.execute("INSERT INTO dot_truth_sets (id, trial_id, detection_run_id, name, time_start_s, time_end_s)"
                 " VALUES ('s', 't', 'd', 'mine', 0, 99)")
    for n, (cam, i) in enumerate(sample):
        if n % 5:
            t = data.tracklets[cam][i]
            conn.execute("INSERT INTO dot_truth_segments (truth_id, camera_instance_id, tracklet_id, first_frame,"
                         " last_frame, label_kind, subject_id, slot_name, method) VALUES ('s', ?, ?, ?, ?, ?, ?, ?, 'one')",
                         (cam, i, t.first_frame, t.last_frame, "slot" if n % 7 else "not_a_marker",
                          None, "p" if n % 7 else None))
    view.sheet.collapsed.clear()
    view.sheet.resize(1500, 900)

    def run():
        _choose(view, "Tracking run mine", ("run", "r"))
        view.run_outcomes = RunOutcomes(["p", "q"], rows, {0: None}, {0: 9.21}, True)
        view._show_source()

    def truth_set():
        view.showing_box.fill()
        view.showing_box.setCurrentIndex(view.showing_box.findText("Truth set mine"))

    def review():
        view.showing_box.setCurrentIndex(0)

    for choose, marks in ((review, "HPD"), (run, "RD"), (truth_set, "TD")):
        choose()
        seen = set()
        for cam, i in sample:
            t = data.tracklets[cam][i]
            frame = t.first_frame + 40
            view.camera_box.setCurrentIndex(view.camera_box.findData(cam))
            view.go_to(t, (t.first_frame, t.last_frame), at_frame=frame)
            view.sheet.repaint()
            _drawn_pane = view.frame.panes[cam]
            _drawn_pane.repaint()
            model = view.sheet.model
            seg = model.at(t, frame)
            seen.add(seg.mark)
            assert _drawn_pane.drawn[i] == (seg.label, seg.human_label)                       # ring
            row = view.sheet._lane_of[i, seg.first][0]                                          # lane
            assert row == (seg.slot if seg.slot in ("p", "q") else row)
            assert seg.slot in ("p", "q") or row not in ("p", "q")
            assert view.sheet.drawn[i, seg.first].startswith(seg.mark)
            headline = model.headline(t, frame)
            assert headline in view.selected_box.text().splitlines()                            # panel
            rect = next(r for r, x, _ in view.sheet._hits if x is t)
            assert headline == view.sheet.tip(t, rect.center().toPoint())[0]                    # hover
        assert seen <= set(marks) and len(seen) > 1
    view.confirm_close = lambda: True
    view.close()


def test_the_wheel_keeps_zooming_in_a_pane_taller_than_the_frame(view):
    _wait_refit(view)
    from PySide6.QtGui import QWheelEvent
    pane = view.frame.panes[view.camera]
    pane.setMinimumSize(0, 0)
    pane.resize(300, 900)                                 # taller than the frame's shape
    assert pane.view is None
    centre = QPointF(150, 450)
    seen = []
    for _ in range(4):
        pane.wheelEvent(QWheelEvent(centre, pane.mapToGlobal(centre), QPoint(), QPoint(0, 120), Qt.NoButton,
                                    Qt.NoModifier, Qt.NoScrollPhase, False))
        seen.append(pane.view[2])
    assert seen == sorted(seen, reverse=True) and len(set(seen)) == 4


def test_a_small_camera_is_view_only_and_a_click_on_it_makes_it_the_large_one(view):
    _wait_refit(view)
    other = next(c for c in view.frame.panes if c != view.camera)
    small = view.frame.panes[other]
    picked, hovered = [], []
    view.frame.tracklet_picked.connect(picked.append)
    view.frame.hovered.connect(lambda *a: hovered.append(a))
    from PySide6.QtGui import QWheelEvent
    centre = QPointF(small.width() / 2, small.height() / 2)
    small.wheelEvent(QWheelEvent(centre, small.mapToGlobal(centre), QPoint(), QPoint(0, 120), Qt.NoButton,
                                 Qt.NoModifier, Qt.NoScrollPhase, False))
    QTest.mouseMove(small, QPoint(40, 40))
    assert small.view is None and not hovered and small._cursor is None
    spot = dot_view.nearest_position(view.data.tracklets[other][1], view.data.frame_at(other, view.sheet.playhead))
    cx, cy, _, scale = small._geometry(small._frame())
    on_dot = QPoint(int((spot[0] - cx) * scale + small.width() / 2), int((spot[1] - cy) * scale + small.height() / 2))
    QTest.mouseClick(small, Qt.LeftButton, Qt.NoModifier, on_dot)
    QTest.qWait(50)
    assert not picked and view.camera == other


def test_accept_and_the_other_decisions_apply_to_every_selected_part(view):
    _wait_refit(view)
    cam = view.camera
    ts = [t for t in view.data.tracklets[cam].values() if t.proposal.slot is not None][:2]
    assert len(ts) == 2
    view.sheet.mark({(t.tracklet_id, view.data.parts_of(t)[0]): t for t in ts})
    view.accept_selected()
    assert all(view.data.decided(t, view.data.parts_of(t)[0]) for t in ts)
    view.undo()
    assert not any(view.data.decided(t, view.data.parts_of(t)[0]) for t in ts)      # one action
    view.other_selected()
    assert all(view.data.decided(t, view.data.parts_of(t)[0]) for t in ts)


def test_a_digit_in_the_right_click_menu_picks_its_entry_and_closes_the_menu(view):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMenu

    _wait_refit(view)
    t = next(iter(view.data.tracklets[view.camera].values()))
    view.go_to(t, view.data.parts_of(t)[0])
    likely = view.likely()
    assert likely
    menus = len(view.findChildren(QMenu))
    shortcuts = []
    view.assign_likely = lambda n: shortcuts.append(n)        # the view's own "1" key
    left_open = []

    def press_1():
        menu = QApplication.activePopupWidget()
        assign = next(a for a in menu.actions() if a.text() == "Assign to")
        menu.setActiveAction(assign)
        QTest.keyClick(menu, Qt.Key_Right)
        QTest.keyClick(QApplication.activePopupWidget(), Qt.Key_1)
        QTest.qWait(50)
        left_open.append(QApplication.activePopupWidget())
        while QApplication.activePopupWidget() is not None:
            QApplication.activePopupWidget().close()

    QTimer.singleShot(100, press_1)
    view.context_menu(t, view.sheet.mapToGlobal(QPoint(10, 10)))
    assert shortcuts == [] and left_open == [None]
    assert [(e.kind, e.slot) for e in view.data.edits_of(t)] == [("assign", likely[0])]
    QTest.qWait(10)
    assert len(view.findChildren(QMenu)) == menus             # the menu is not kept
