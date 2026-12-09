# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0
"""The tool windows' pictures: frame numbers off the GUI thread, pictures from the dot view's frame service."""
from __future__ import annotations

import sqlite3

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject, Signal
from PySide6.QtGui import QColor, QImage

from app.ui import dot_view
from app.ui import tool_frames as tf


def _jpeg() -> bytes:
    image = QImage(32, 18, QImage.Format_RGB32)
    image.fill(QColor("#406080"))
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "JPG")
    return bytes(data)


class Timing:
    """A timing of two frames per second whose video ``v1`` has 10 frames."""

    def lookup(self, t, svid):
        return None if t < 0 else int(t * 2)


class PolicyLike(Timing):
    class _Ledger:
        frames = range(10)

    class _Video:
        ledger = None

    def __init__(self):
        self._Video.ledger = self._Ledger
        self.policy = self

    def clock(self):
        return self

    @property
    def videos(self):
        return {"v1": self._Video}

    def lookup(self, t, svid):
        return int(t * 2) if 0 <= t < 5 else None

    def frame_to_global_time(self, ordinal, svid):
        return 0.0


def test_a_time_outside_a_time_map_gives_the_nearer_end_of_the_video():
    timing = PolicyLike()
    assert tf.ordinal_at(timing, "v1", 2.0) == 4
    assert tf.ordinal_at(timing, "v1", -3.0) == 0 and tf.ordinal_at(timing, "v1", 99.0) == 9
    assert tf.ordinal_at(Timing(), "v1", -1.0) is None                       # another timing: no frame is said so


class FakeService(QObject):
    frame_ready, frame_missing = Signal(str, int), Signal(str, int)
    made: list = []

    def __init__(self, cameras):
        super().__init__()
        self.cameras, self.requests, self.widths, self.held, self.down = cameras, [], [], {}, False
        FakeService.made.append(self)

    def request(self, svid, ordinal):
        self.requests.append((svid, ordinal))
        return (svid, ordinal) in self.held

    def get(self, svid, ordinal):
        return self.held.get((svid, ordinal))

    def set_max_width(self, width):
        self.widths.append(width)

    def failure(self, svid, ordinal):
        return "gone"

    def shutdown(self):
        self.down = True


def _frames(monkeypatch, qapp, timing=None):
    FakeService.made = []
    monkeypatch.setattr(dot_view, "make_frame_service", lambda data, cameras: FakeService(cameras))
    monkeypatch.setattr(tf, "load_timing", lambda conn, capture, sync: (timing or Timing(), {"cam1": "v1"}))
    monkeypatch.setattr(tf, "capture_cameras", lambda conn, capture: {"A": ("cam1", "a.mp4"), "B": ("cam2", "b.mp4")})
    monkeypatch.setattr("posetrak.db.db.open_session", lambda path: sqlite3.connect(":memory:"))
    frames = tf.ToolFrames("x.db", "capture")
    got = []
    frames.picture.connect(lambda *a: got.append(a))
    failed = []
    frames.failed.connect(lambda *a: failed.append(a))
    return frames, got, failed


def _wait(qapp, condition, seconds=3.0):
    import time

    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        qapp.processEvents()
    assert condition()


def test_the_picture_of_a_camera_comes_from_the_service_at_its_frame_number(qapp, monkeypatch):
    frames, got, failed = _frames(monkeypatch, qapp)
    frames.show(1.5, ["A", "B"])                         # asked before the timing is there
    frames.use("sync")
    _wait(qapp, lambda: FakeService.made and FakeService.made[0].requests)
    service = FakeService.made[0]
    assert service.cameras == [{"shot_video_id": "v1", "file_path": "a.mp4"}]      # B has no video in the timing
    assert service.requests == [("v1", 3)]
    service.held[("v1", 3)] = (_jpeg(), 32, 18, 0, 0, 32, 18)
    service.frame_ready.emit("v1", 3)
    assert got and got[0][:2] == ("A", 3) and not got[0][2].isNull() and not failed
    service.frame_ready.emit("v1", 4)                    # a frame no longer wanted
    assert len(got) == 1
    service.frame_missing.emit("v1", 3)
    assert failed[-1] == ("A", "A: gone")
    frames.close()
    assert service.down


def test_moving_the_time_reduces_the_pictures_until_it_settles(qapp, monkeypatch):
    frames, got, _ = _frames(monkeypatch, qapp)
    frames.use("sync")
    frames.show(0.0, ["A"])
    _wait(qapp, lambda: FakeService.made and FakeService.made[0].requests)
    service = FakeService.made[0]
    assert not service.widths or service.widths[-1] is None      # the first picture is whole
    frames.show(0.5, ["A"])                               # a second request at once: the playhead is moving
    assert service.widths[-1] is not None
    _wait(qapp, lambda: service.widths[-1] is None)       # whole again after the pause
    assert service.requests[-1] == ("v1", 1)              # and the shown frame is asked for again
    frames.close()


def test_a_timing_that_cannot_be_loaded_is_said(qapp, monkeypatch):
    frames, _, failed = _frames(monkeypatch, qapp)
    monkeypatch.setattr(tf, "load_timing", lambda *a: (_ for _ in ()).throw(ValueError("no such timing\nmore")))
    frames.use("sync")
    _wait(qapp, lambda: failed)
    assert failed[0] == ("", "No picture: no such timing")
    frames.close()
