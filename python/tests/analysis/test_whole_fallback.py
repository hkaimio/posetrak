# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Which cameras are read whole by themselves, when, and what becomes of their timing."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("sync_device.wand_fine")

from posetrak.analysis import fine_timing, whole_fallback as whole
from posetrak.analysis import wand_demonstrator as demo
from posetrak.db import camera_timings
from posetrak.db.camera_timings import OTHER_TAKE
from posetrak.db.db import create_session, open_session
from posetrak.db.wand_analysis import selected_wand_config_id, wand_qualification
from posetrak.sync.qualification_text import whole_helps

from tests.analysis.fine_timing_rig import make_capture

ROW = whole.Waiting("quick-id", "video", "capture", "cam", "Left", "bundle")


@pytest.fixture(scope="module")
def failed_capture(tmp_path_factory):
    """The left camera sees the beacon only where a quick timing does not look long enough, the middle one never."""
    return make_capture(tmp_path_factory.mktemp("hidden"), dict(
        left=dict(dark=lambda t: not 20 <= t < 44), middle=dict(dark=lambda t: True), right={}))


@pytest.fixture(scope="module")
def jumped_capture(tmp_path_factory):
    """The left camera loses a frame where a quick timing does not look."""
    return make_capture(tmp_path_factory.mktemp("jump"))


def copy(capture, folder):
    return Path(shutil.copy(capture[0], folder / "session.db"))


def cameras(path):
    with demo.connect(path, readonly=True) as session:
        return [w.camera for w in whole.waiting(session)]


# --- which cameras ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("codes, timed, helps", [
    (["cam:domain0:beacon_not_seen_long_enough", "cam:none_timing", "cam:only_quick"], True, True),
    (["cam:domain0:beacon_not_seen_long_enough", "cam:none_timing"], False, True),
    (["cam:coarse_timing", "cam:only_quick"], True, True),
    (["cam:domain0:unresolved_epoch_contradiction"], True, True),
    (["cam:none_timing", "cam:code_not_read"], True, True),  # other cameras read it, so the beacon was on
    (["cam:none_timing", "cam:code_not_read"], False, False),
    (["cam:domain0:beacon_not_still", "cam:none_timing"], True, False),
    (["cam:none_timing", "leds_not_at_survey"], True, False),
    (["cam:ambiguous_time_domain", "cam:none_timing"], True, False),
    (["other:none_timing"], True, False),
    ([], True, False),
])
def test_a_video_is_read_whole_only_for_what_more_pictures_can_solve(codes, timed, helps):
    assert whole_helps(codes, "cam", timed) is helps


def test_a_camera_that_saw_the_beacon_briefly_is_read_whole_once_and_joins_the_timing(failed_capture, tmp_path):
    path = copy(failed_capture, tmp_path)
    assert cameras(path) == ["left"]  # not the one that never saw the beacon
    with demo.connect(path, readonly=True) as session:
        row, = whole.waiting(session)
    events = []
    whole.read_whole(path, row, progress=events.append)
    assert {e["video_id"] for e in events if e.get("percent") is not None} == {"left-video"}
    with demo.connect(path, readonly=True) as session:
        key = selected_wand_config_id(session, "capture")
        assert key != failed_capture[1]
        record = wand_qualification(session, key)
        assert record.camera_levels == dict(left="fine", middle="none", right="fine")
        assert record.quick == {"middle", "right"}
        assert session.execute("SELECT mode,COUNT(*) FROM camera_timings GROUP BY mode").fetchall() == [
            ("quick", 3), ("whole", 1)]
    assert cameras(path) == []


@pytest.mark.parametrize("busy", [False, True])
def test_an_analysis_by_a_person_reads_whole_only_what_a_quick_timing_missed(failed_capture, tmp_path, busy):
    path, events = copy(failed_capture, tmp_path), []
    reader = whole.file_lock.FileLock(whole.file_lock.COMPUTER / "posetrak-whole-timing.lock")
    assert not busy or reader.acquire()
    with demo.connect(path) as session:
        request, sources = demo.default_inputs(
            session, "capture", target_path=failed_capture[0].parent / "target.json", quick=True)
        assert whole.readings(session, "capture", request, sources) == {
            "left-video": "whole", "middle-video": "untimed", "right-video": "timed"}
        result = whole.analyze(session, "capture", request=request, sources=sources, output=tmp_path / "out",
                               progress=events.append, camera_dir=tmp_path / "cameras")
        levels = {c: v["level"] for c, v in result["cameras"].items()}
        assert levels == dict(left="none" if busy else "fine", middle="none", right="fine")
        assert {e["video_id"] for e in events if e.get("percent") is not None} == (set() if busy else {"left-video"})
        assert whole.readings(session, "capture", request, sources)["left-video"] == ("whole" if busy else "timed")
        both = dict(request, options=camera_timings.own_options(request["options"], False))
        assert whole.readings(session, "capture", both, sources)["right-video"] == "whole"
    reader.release()


@pytest.mark.parametrize("case", ["file", "readout", "lens", "video", "other take", "disagrees", "evidence"])
def test_a_camera_that_cannot_be_helped_is_left_alone(failed_capture, tmp_path, case):
    path = copy(failed_capture, tmp_path)
    with demo.connect(path) as session:
        if case == "file":
            session.execute("UPDATE capture_videos SET file_path=? WHERE id='left-video'", (str(tmp_path / "gone.mp4"),))
        elif case == "readout":
            session.execute("DELETE FROM camera_mode_readouts")
        elif case == "lens":
            session.execute("UPDATE capture_videos SET intrinsics_calibration_id=NULL")
        elif case == "video":  # replaced: its quick timing comes first
            session.execute("UPDATE capture_videos SET sha256='another' WHERE id='left-video'")
        elif case == "evidence":
            session.execute("UPDATE camera_timings SET bundle=?", (str(tmp_path / "gone"),))
        else:
            raw, = session.execute("SELECT manifest_json FROM sync_wand_analyses").fetchone()
            manifest = json.loads(raw)
            why = f"its video starts late, {OTHER_TAKE}" if case == "other take" else "its clock disagrees"
            manifest["offline_admission"]["left_out"] = dict(left=why)
            session.execute("UPDATE sync_wand_analyses SET manifest_json=?", (json.dumps(manifest),))
    assert cameras(path) == (["left"] if case == "disagrees" else [])


def test_a_camera_whose_clock_jumps_is_read_whole_and_keeps_the_measured_times(jumped_capture, tmp_path):
    path = copy(jumped_capture, tmp_path)
    assert cameras(path) == []
    with open_session(path) as session:
        fine_timing.refine_range(session, "capture", 40, 44)
    assert cameras(path) == []  # a stretch without the errors
    with open_session(path) as session:
        fine = fine_timing.refine_range(session, "capture", 17, 29)
    left = fine.cameras[0]
    assert left.fine and left.notes  # used at once, with the note
    assert cameras(path) == ["left"]
    with demo.connect(path, readonly=True) as session:
        row, = whole.waiting(session)
    whole.read_whole(path, row)
    with open_session(path) as session:
        # No straight clock fits this video, so the quick one with its corrections stays.
        assert selected_wand_config_id(session, "capture") == jumped_capture[1]
        assert fine_timing.range_timing(session, "capture", 17, 29).cameras[0].notes == left.notes
        # Nor does the whole one push it out when the cameras are put together again.
        request, sources = demo.default_inputs(
            session, "capture", target_path=jumped_capture[0].parent / "target.json", quick=True)
        again = demo.analyze(session, "capture", output=tmp_path / "again", request=request, sources=sources,
                             camera_dir=tmp_path / "cameras")
        assert again["sync_config_id"] == jumped_capture[1]


def test_a_frame_lost_while_the_beacon_is_hidden_is_found_and_explained(tmp_path):
    """The clocks before and after the gap differ by a frame, which no single clock can hide."""
    folder = tmp_path / "made"
    folder.mkdir()
    path, quick = make_capture(folder, dict(
        left=dict(at=lambda t: t + (1 / 60 if t >= 24 else 0), dark=lambda t: 20 <= t < 30), middle={}, right={}))
    with demo.connect(path, readonly=True) as session:
        before = wand_qualification(session, quick)
        assert before.camera_levels["left"] == "none", before
        row, = whole.waiting(session)
    assert row.camera == "left"
    whole.read_whole(path, row)
    with demo.connect(path, readonly=True) as session:
        assert wand_qualification(session, selected_wand_config_id(session, "capture")).camera_levels == dict(
            left="none", middle="fine", right="fine")
        raw, = session.execute("SELECT manifest_json FROM sync_wand_analyses ORDER BY rowid DESC").fetchone()
        assert json.loads(raw)["offline_admission"]["left_out"] == dict(
            left="its own check footage does not agree with its clock")
        assert whole.waiting(session, {row.timing_id}) == []


# --- when ---------------------------------------------------------------------------------------------------


def work(path, row, cancel, pause, messages):
    """Stands in for the reading: 100 steps of 20 ms, held while paused; writes each start and end down."""
    log = Path(path).with_suffix(".log")
    with log.open("a") as file:
        file.write(f"start {row.timing_id}\n")
    for percent in range(100):
        while pause.is_set() and not cancel.is_set():
            time.sleep(0.01)
        if cancel.is_set():
            return
        messages.put(("progress", dict(stage="decode", video_id=row.video_id, percent=percent, passes=1)))
        time.sleep(0.02)
    with log.open("a") as file:
        file.write(f"end {row.timing_id}\n")
    messages.put(("done", "no clock" if row.camera == "Bad" else ""))


class Host:
    """A program with a session open."""

    def __init__(self, path):
        self.path, self.shown = path, []
        self.reader = whole.WholeFallback(path, lambda *a: self.shown.append(a), target=work)
        self.reader.start()

    @property
    def log(self):
        path = self.path.with_suffix(".log")
        return path.read_text().splitlines() if path.exists() else []

    @property
    def line(self):
        return self.shown[-1][1] if self.shown else None

    def until(self, condition, seconds=30):
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, (self.shown[-3:], self.log)
            time.sleep(0.01)


@pytest.fixture
def host(tmp_path, monkeypatch):
    path = tmp_path / "session.db"
    create_session(path).close()
    rows = [ROW]
    monkeypatch.setattr(whole, "waiting", lambda session, tried=(): [r for r in rows if r.timing_id not in tried])
    monkeypatch.setattr(whole, "POLL_S", 0.05)
    monkeypatch.setattr(whole, "HELD_POLL_S", 0.05)
    monkeypatch.setattr(whole.psutil, "sensors_battery", lambda: None)
    hosts = []

    def make():
        hosts.append(Host(path))
        return hosts[-1]

    make.rows = rows
    yield make
    for h in hosts:
        h.reader.close()


def test_the_progress_is_shown_and_a_video_is_read_once(host):
    host.rows.append(replace(ROW, timing_id="bad-id", camera="Bad"))
    h = host()
    h.until(lambda: len([s for s in h.shown if s[1] == ""]) == 2)
    assert ("capture", "Left: reading the whole video, 40 %", False) in h.shown
    assert h.log == ["start quick-id", "end quick-id", "start bad-id", "end bad-id"]
    assert h.shown[-1] == ("capture", "", True)
    h.reader.close()
    again = host()  # also the one that failed is not tried again
    time.sleep(0.5)
    assert again.shown == [] and len(h.log) == 4
    host.rows[:] = [replace(ROW, timing_id="new-video")]
    third = host()
    third.until(lambda: "end new-video" in third.log)


def test_a_camera_a_person_left_out_is_not_read(host, monkeypatch):
    monkeypatch.setattr(whole, "left_out_cameras", lambda session, capture: {"left-camera": "Left"})
    host.rows[:] = [replace(ROW, camera_id="left-camera"), replace(ROW, timing_id="other-id", camera_id="other")]
    h = host()
    h.until(lambda: "end other-id" in h.log)
    time.sleep(0.3)
    assert h.log == ["start other-id", "end other-id"]


def test_a_stopped_reading_goes_on_after_a_restart_only(host):
    h = host()
    h.until(lambda: h.line and h.line.endswith(" %"))
    h.reader.stop()
    h.until(lambda: h.shown[-1] == ("capture", "", False))
    time.sleep(0.5)
    assert h.log == ["start quick-id"]
    h.reader.close()
    again = host()
    again.until(lambda: again.line and again.line.endswith(" %"))
    again.reader.close()  # the program ends in the middle
    assert not again.reader.is_alive()
    third = host()
    third.until(lambda: "end quick-id" in third.log)


@pytest.mark.parametrize("reason", ["recording", "battery"])
def test_a_reading_waits_for_the_computer(host, monkeypatch, reason):
    lock, power = whole.daemon_lock(), SimpleNamespace(power_plugged=True)
    monkeypatch.setattr(whole.psutil, "sensors_battery", lambda: power)

    def hold(on):
        if reason == "battery":
            power.power_plugged = not on
        else:
            while on and not lock.acquire():
                pass
            on or lock.release()

    hold(True)
    h = host()
    time.sleep(0.5)
    assert h.log == []
    hold(False)
    h.until(lambda: h.line and h.line.endswith(" %"))
    hold(True)
    h.until(lambda: ", waits " in h.line)
    before = len(h.shown)
    time.sleep(0.5)
    assert len(h.shown) == before and "end quick-id" not in h.log
    hold(False)
    h.until(lambda: "end quick-id" in h.log)


def test_two_programs_read_one_video_at_a_time_and_each_only_once(host):
    host.rows.append(replace(ROW, timing_id="second"))
    a, b = host(), host()
    a.until(lambda: len(a.log) == 4)
    assert a.log == ["start quick-id", "end quick-id", "start second", "end second"]


def test_every_program_can_see_what_is_read(host):
    h = host()
    h.until(lambda: h.line and h.line.endswith(" 40 %"))
    doing, percent = whole.being_read(h.path, "capture")
    assert doing == "Left: reading the whole video" and percent >= 40
    assert whole.being_read(h.path, "another") is None
    path = whole._running_path(h.path)
    left_behind = path.read_bytes()
    h.until(lambda: h.shown[-1][1] == "")
    assert whole.being_read(h.path, "capture") is None
    h.reader.close()
    path.write_bytes(left_behind)  # as after the program was killed
    assert whole.being_read(h.path, "capture") is None


def test_a_reader_of_its_state_does_not_stop_the_reading(host):
    h = host()
    h.until(lambda: h.line and h.line.endswith(" %"))
    with whole._running_path(h.path).open():
        h.until(lambda: "end quick-id" in h.log)
    h.until(lambda: h.shown[-1] == ("capture", "", True))
