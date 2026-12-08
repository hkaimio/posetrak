# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Progress inside a calibration: steps inside a window, and tracks tested after the windows."""
from types import SimpleNamespace

from posetrak.markers import calibrate


def test_a_window_reports_each_of_its_steps():
    ctx = SimpleNamespace(svid_by_cam={}, states={}, sync_table=None)
    steps = []
    assert calibrate.window_tracks(ctx, 0.0, 6.0, step=lambda: steps.append(1)) == []
    assert len(steps) == calibrate.WINDOW_STEPS


def test_testing_the_tracks_reports_each_track(monkeypatch):
    monkeypatch.setattr(calibrate, "test_track", lambda ctx, t: [])
    track = SimpleNamespace(window=(0, 6), members=[("c", 1)], times=[], points=[])
    seen = []
    fits = calibrate.fit_tracks(None, [track, track, track], lambda done, total: seen.append((done, total)))
    assert len(fits) == 3 and seen == [(1, 3), (2, 3), (3, 3)]
