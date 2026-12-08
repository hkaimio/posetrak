# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Right-clicking a place in a camera picture of the dot view asks the detector why there is, or is not, a dot there."""

from types import SimpleNamespace

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from app.ui import dot_view

from .test_refit import app  # noqa: F401
from .test_unassigned import Data, _window


def test_a_right_click_without_a_ring_names_the_place_in_picture_pixels(app, monkeypatch):  # noqa: F811
    menus = []

    class Menu:                                              # a real menu would block the test
        def __init__(self, *_):
            self.actions = []
            menus.append(self)

        def addAction(self, text, fn=None):
            self.actions.append((text, fn))

        def exec(self, *_):
            pass

    monkeypatch.setattr(dot_view, "QMenu", Menu)
    window = _window(monkeypatch, Data())
    pane = window.frame.panes["a"]
    pane.resize(200, 100)
    monkeypatch.setattr(pane, "_frame", lambda: (b"", 400, 200, 0, 0, 400, 200))     # a 400x200 picture shown whole
    pane._rings, pane._outlines = [], []
    asked = []
    pane.why_requested.connect(lambda *a: asked.append(a[:4]))
    QTest.mouseClick(pane, Qt.RightButton, Qt.NoModifier, QPoint(50, 25))
    assert asked == [("a", 100.0, 50.0, None)]
    pane._outlines = [(QPointF(60, 30), "slot_x")]
    QTest.mouseClick(pane, Qt.RightButton, Qt.NoModifier, QPoint(55, 28))
    assert asked[-1] == ("a", 120.0, 60.0, "slot_x")                                  # the outline's centre, not the click
    assert [t for t, _ in menus[0].actions] == ["Why not detected here?"]
    assert [t for t, _ in menus[1].actions] == ["Why is slot_x not detected here?"]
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
