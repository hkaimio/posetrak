# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Right-clicking a place in a camera picture of the dot view asks the detector why there is, or is not, a dot there."""

from types import SimpleNamespace

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from app.ui import dot_view

from .test_refit import app  # noqa: F401
from .test_unassigned import Data, _window


def _move(pane, x, y):
    """The pointer moves to (x, y) of the pane (an event of its own: QTest.mouseMove leaves the cursor where the
    next test would find it)."""
    pane.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, QPointF(x, y), QPointF(x, y), Qt.NoButton, Qt.NoButton, Qt.NoModifier))


def _asked_by_pane(window, monkeypatch):
    pane = window.frame.panes["a"]
    pane.resize(200, 100)
    monkeypatch.setattr(pane, "_frame", lambda: (b"", 400, 200, 0, 0, 400, 200))     # a 400x200 picture shown whole
    pane._rings, pane._outlines = [], []
    pane.setUpdatesEnabled(False)               # a repaint would clear the outlines the test sets
    return pane


def test_hover_names_the_place_in_picture_pixels(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, Data())
    monkeypatch.setattr(window, "ask_why", lambda *a: None)
    pane = _asked_by_pane(window, monkeypatch)
    hovered, clicks = [], []
    pane.hovered.connect(lambda *a: hovered.append(a))
    pane.clicked.connect(lambda: clicks.append(1))
    _move(pane, 50, 25)
    assert hovered == [("a", 100.0, 50.0, None)] and pane._cursor == QPointF(50, 25)
    pane._outlines = [(QPointF(60, 30), "slot_x")]
    _move(pane, 55, 28)
    assert hovered[-1] == ("a", 120.0, 60.0, "slot_x")                              # the outline's centre, not the pointer
    QTest.mouseClick(pane, Qt.LeftButton, Qt.NoModifier, QPoint(50, 25))
    assert clicks == [1]
    window.unsaved = False
    window.close()


def test_over_a_dot_there_is_no_question_and_in_empty_space_there_is(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, Data())
    monkeypatch.setattr(window, "ask_why", lambda *a: None)
    pane = _asked_by_pane(window, monkeypatch)
    pane._rings = [(QPointF(150, 50), window.data.tracklets["a"][1])]
    _move(pane, 50, 25)
    assert window.why_timer.isActive() and window._why_next[:3] == ("a", 100.0, 50.0)
    _move(pane, 155, 52)                                    # onto the dot before the pointer had rested
    assert not window.why_timer.isActive() and window._why_next is None
    window._why_asked = ("a", None, window._why_seq - 1)    # an answer to a place the pointer has left
    window._show_why({"why": ("no dot: nothing above 235", "details")})
    assert window.why_line.text() == ""
    window.unsaved = False
    window.close()


def test_the_answer_is_one_line_with_the_details_in_its_tooltip(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, Data())
    monkeypatch.setattr(window, "ask_why", lambda *a: None)
    window._why_asked = ("a", "slot_x", window._why_seq)
    window._show_why({"why": ("no dot: brightest 162, threshold 235 · passes at 160", "details")})
    assert window.why_line.text() == "slot_x: no dot: brightest 162, threshold 235 · passes at 160"
    assert window.why_line.toolTip() == "details" and window._why_asked is None
    window.why_hover("a", 1.0, 2.0, None)
    assert window.why_timer.isActive() and window._why_next == ("a", 1.0, 2.0, None)
    assert window.why_timer.interval() == 400
    before = window._why_seq
    window.why_hover("a", 5.0, 6.0, None)                  # moving drops the answer shown and the one in flight
    assert window.why_line.text() == "" and window._why_seq == before + 1
    assert not hasattr(window, "why_pin")
    window.unsaved = False
    window.close()


def test_the_question_goes_to_a_worker_with_the_runs_own_settings(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, Data())
    window.data.conn.execute("INSERT INTO detection_runs (id, shot_id, sync_config_id, time_start_s, time_end_s,"
                             " detector_model, pose_model, created_at) VALUES ('d', 'cap', 'sync', 1.0, 9.0, 'x', 'y', '2026-01-01')")
    made = []

    class Worker:
        def __init__(self, *args, run_id=None):
            made.append((args, run_id))
            self.verdict = self.failed = self.busy = SimpleNamespace(connect=lambda f: None)
            self.asked = []

        def start(self):
            pass

        def why(self, *args):
            self.asked.append(args)

        def stop(self):
            pass

    monkeypatch.setattr("app.pose.dot_detection.DotCheckWorker", Worker)
    window.ask_why("a", 12.0, 34.0)
    window.ask_why("a", 5.0, 6.0)
    assert len(made) == 1 and made[0][1] == "d" and made[0][0][1:4] == ("cap", "sync", 1.0)
    assert window.why_worker.asked == [("a", int(round(window.frame.t * dot_view_rate())), (12.0, 34.0)),
                                       ("a", int(round(window.frame.t * dot_view_rate())), (5.0, 6.0))]
    window.unsaved = False
    window.close()
    assert window.why_worker is None


def dot_view_rate():
    from .test_refit import RATE
    return RATE


def test_the_question_covers_an_area_that_follows_the_zoom(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, Data())
    pane = window.frame.panes["a"]
    pane.resize(200, 100)
    monkeypatch.setattr(pane, "_frame", lambda: (b"", 400, 200, 0, 0, 400, 200))
    assert pane.query_radius() == 24.0                       # 0.5 widget pixels per picture pixel
    pane.view = [200.0, 100.0, 25.0]                          # 8 widget pixels per picture pixel
    assert pane.query_radius() == 3.0
    window.unsaved = False
    window.close()


def test_the_tools_row_opens_the_detection_window_on_the_run_range_playhead_and_camera(app, monkeypatch):  # noqa: F811
    window = _window(monkeypatch, Data())
    window.data.conn.execute("INSERT INTO detection_runs (id, shot_id, sync_config_id, time_start_s, time_end_s,"
                             " detector_model, pose_model, created_at) VALUES ('d', 'cap', 'sync', 1.0, 9.0, 'x', 'y', '2026-01-01')")
    opened = []
    monkeypatch.setattr("app.ui.dot_detection_window.open_dot_detection",
                        lambda *a, **k: opened.append(a[2:]) or SimpleNamespace())
    window.detect_dots()
    assert opened[-1][2:] == ((1.0, 9.0), window.frame.t, window.data.labels.get(window.camera, window.camera))
    window.detect_dots((3.0, 4.0))                           # a dragged range wins
    assert opened[-1][2] == (3.0, 4.0)
    window.unsaved = False
    window.close()
