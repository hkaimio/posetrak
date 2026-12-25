# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What the capture page says is still to do, what "Details" shows, and their buttons."""
from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QProgressBar, QPushButton

from app.ui.capture_steps import Action, CaptureSteps, page_state, tone_colour
from posetrak.db.calibrations import calibration_name
from posetrak.db.capture_status import (
    CaptureStatus,
    PositionsStatus,
    TimingKind,
    TimingStatus,
)
from posetrak.db.manual_sync import ManualSync
from posetrak.db.missing_videos import CameraState, CaptureCamera, ExpectedFile

_WAND = TimingStatus(TimingKind.WAND, "w", "policy-time-map-v2", None, True, 4, 4, "Ready · 4 of 4 cameras")
_BRIEF = replace(_WAND, cameras_timed=3, words="Ready · quick · 3 of 4 cameras",
                 untimed=(("cam 2", "beacon_not_seen_long_enough"),))
_NONE = TimingStatus(TimingKind.NONE, cameras=4)
_NO_POSITIONS = PositionsStatus(None, None, 0, 4, (), None, None, None)
_ALL = PositionsStatus("cal", "Wand, 2026-01-02", 4, 4, (), 3.14, True, None)
_THREE = replace(_ALL, cameras_covered=3, missing=("cam 4",))
_WITH = CaptureCamera("1", "cam 1", CameraState.VIDEO)
_LOST = CaptureCamera("3", "cam 3", CameraState.MISSING, "no video of it was copied")
_GIVEN_UP = replace(_LOST, state=CameraState.SKIPPED)


def _state(timing=_WAND, positions=_ALL, **options):
    return page_state(CaptureStatus(timing, positions, ()), **options)


def _labels(row):
    return [b.label for b in row.buttons]


def _said(state):
    return [(line.level, line.headline, line.detail) for line in state.lines]


@pytest.mark.parametrize("timing, positions, options, filled, headlines", [
    (_NONE, _NO_POSITIONS, {"cameras": [_WITH, _LOST]}, ["Find videos…"],
     ["Video of cam 3 missing", "No timing", "No camera positions"]),
    (_NONE, _NO_POSITIONS, {}, ["Find timing…"], ["No timing", "No camera positions"]),
    (replace(_WAND, selected=False), _ALL, {}, ["All timings…"], ["No timing selected"]),
    (replace(_NONE, kind=TimingKind.UNREADABLE), _ALL, {"refusal": "why"}, ["Find timing…"],
     ["The timing cannot be read"]),
    (_BRIEF, _ALL, {}, ["Time again…"], ["cam 2 has no timing"]),
    (_WAND, _NO_POSITIONS, {}, ["Set camera positions…"], ["No camera positions"]),
    (_WAND, _NO_POSITIONS, {"panel_open": True}, [], ["No camera positions"]),  # the filled button is in the panel
    (_WAND, replace(_NO_POSITIONS, waiting_id="r"), {}, ["Review result…"], ["No camera positions"]),
    (_WAND, _THREE, {}, ["New calibration…"], ["cam 4 has no position"]),
    (_WAND, _THREE, {"dismissed": True}, [], ["All ready"]),
    (_WAND, _ALL, {"cameras": [_WITH, _GIVEN_UP]}, [], ["All ready"]),
])
def test_what_is_to_do_in_its_order_with_at_most_one_filled_button(timing, positions, options, filled, headlines):
    state = _state(timing, positions, **options)
    assert [line.headline for line in state.lines] == headlines
    buttons = [b for row in (*state.lines, state.videos, state.timing, state.positions) for b in row.buttons]
    assert [b.label for b in buttons if b.primary] == filled and state.filled == bool(filled)


def test_a_camera_without_timing_is_to_do_with_its_reason():
    assert _said(_state(_BRIEF)) == [("todo", "cam 2 has no timing", "it saw the beacon too briefly")]
    wand = {"beacon": False, "id": "t-wand", "surveyed": None}
    assert _state(_BRIEF, target=wand).lines[0].detail == "it saw the wand too briefly"
    several = replace(_BRIEF, untimed=(("cam 1", "new_video"), ("cam 2", ""), ("cam 4", "new_video")))
    assert _said(_state(several)) == [
        ("todo", "cam 1, cam 4 have no timing", "the videos came after the timing"),
        ("todo", "cam 2 has no timing", "")]
    # What has no video is said once.
    assert [line.headline for line in _state(replace(_BRIEF, untimed=(("cam 3", ""),)), cameras=[_LOST]).lines] == [
        "Video of cam 3 missing"]
    manual = replace(_NONE, kind=TimingKind.MANUAL, cameras_timed=3, untimed=(("cam 2", ""),))
    assert _labels(_state(manual).lines[0]) == ["Edit manually…"]


def _said_of(state, moments=(), **options):
    return ManualSync("2", "cam 2", state, "cam 1" if moments else None, moments, None, **{"why": "", **options})


def test_the_ways_for_a_camera_without_timing_and_back(qapp):
    line, = _state(replace(_BRIEF, ids={"cam 2": "2"})).lines
    assert _labels(line) == ["Time again…", "Other ways"]
    assert [(b.label, b.action, b.cameras) for b in line.buttons[1].menu] == [
        ("Manual sync…", Action.MANUAL_SYNC, ("2",)), ("Leave out", Action.LEAVE_OUT, ("2",))]
    two = _state(replace(_BRIEF, untimed=(("cam 1", ""), ("cam 2", "")))).lines[0].buttons[1].menu
    assert [b.label for b in two] == [
        "Manual sync of cam 1…", "Leave cam 1 out", "Manual sync of cam 2…", "Leave cam 2 out"]

    linked = _state(replace(_WAND, manual=(_said_of("used", ((1, 2), (3, 4))),)))
    assert _said(linked) == [("ok", "All ready", "1 manual sync")]
    assert _labels(linked.cameras[0]) == ["Change…", "Remove"] and "accuracy not known" in linked.cameras[0].facts
    left_out = _state(replace(_WAND, manual=(_said_of("left_out"),)), replace(_ALL, missing=("cam 2",)))
    assert _said(left_out) == [("ok", "All ready", "cam 2 left out")]  # nor is its position waited for
    back, = left_out.cameras[0].buttons
    assert (back.label, back.action, back.cameras) == ("Use cam 2", Action.USE_CAMERA, ("2",))
    assert _labels(_state(replace(_WAND, manual=(_said_of("beacon", ((1, 2), (3, 4))),))).cameras[0]) == ["Remove"]

    steps, asked = CaptureSteps(), []
    steps.requested.connect(lambda action, cameras: asked.append((action, cameras)))
    steps.show_state(_state(replace(_BRIEF, ids={"cam 2": "2"})))
    ways, = [b for b in steps.findChildren(QPushButton) if b.text() == "Other ways"]
    for action in ways.menu().actions():
        action.trigger()
    assert asked == [(Action.MANUAL_SYNC, ("2",)), (Action.LEAVE_OUT, ("2",))]


def test_video_lines():
    two = _state(cameras=[_WITH, _LOST, replace(_LOST, camera_id="4", label="cam 4")])
    assert _said(two) == [("todo", "Videos of cam 3, cam 4 missing", "no video of it was copied")]
    find, give_up = two.lines[0].buttons
    assert find.action is Action.FIND_VIDEOS and give_up.cameras == ("3", "4")
    further = replace(_WITH, files=(ExpectedFile("B.MP4"),), reason="B.MP4 is not there")
    assert _said(_state(cameras=[further])) == [("todo", "A further video of cam 1 is missing", "B.MP4 is not there")]
    failed = _state(cameras=[_WITH, _LOST], unreadable={"cam 1": "cannot be read", "cam 3": "file not found"})
    assert [line.headline for line in failed.lines] == ["Video of cam 3 missing", "File check of cam 1 failed"]
    assert _labels(failed.lines[1]) == ["Check files now"]
    assert _said(_state(export_problem="the folder is full")) == [("todo", "Not exported", "the folder is full")]
    assert _said(_state(looking=True)) == [("quiet", "Looking at the videos…", "")]
    assert _said(_state(replace(_NONE, cameras=0), replace(_NO_POSITIONS, cameras=0))) == [("quiet", "No videos", "")]


def test_timing_detail():
    target = {"beacon": True, "id": "beacon-1", "surveyed": "2026-01-02T10:00:00"}
    wand = _state(target=target).timing
    assert (wand.state, wand.facts) == ("Ready · 4 of 4 cameras", "Using beacon: beacon-1 · surveyed 2026-01-02")
    assert _labels(wand) == ["Time again…", "Set manually…", "All timings…"]
    assert "No effect" in wand.buttons[1].disabled

    none = _state(_NONE).timing
    assert none.state == "None" and not any(b.disabled for b in none.buttons)
    assert _labels(none) == ["Find timing…", "Set manually…", "All timings…"]

    manual = _state(replace(_NONE, kind=TimingKind.MANUAL, cameras_timed=3, untimed=(("cam 2", ""),))).timing
    assert manual.state == "Manual sync · 3 of 4 cameras"
    assert _labels(manual) == ["Find timing…", "Edit manually…", "All timings…"] and not manual.buttons[1].disabled

    old = _state(replace(_NONE, kind=TimingKind.UNREADABLE, format="policy-time-map-v1"))
    assert _said(old) == [("bad", "The timing cannot be read", "Made by an older version.")]
    assert old.timing.state == "Cannot be read"
    assert _state(replace(_NONE, cameras=0)).timing.buttons[0].disabled == "This capture has no videos."


def test_positions_detail():
    row = _state(positions=_THREE).positions
    assert (row.state, row.facts) == ("Wand, 2026-01-02 · 3 of 4 cameras", "fit error up to 3.1 px · floor")
    assert _labels(row) == ["Change…", "Check…"]
    assert _labels(_state(positions=_THREE, panel_open=True).positions) == ["Close", "Check…"]
    flat = _state(positions=replace(_ALL, floor=False, fit_px=None)).positions
    assert (flat.facts, flat.warning) == ("", "⚠ no floor")
    newer = _state(positions=replace(_ALL, waiting_id="r"))
    assert newer.positions.facts.endswith("a newer result is waiting") and newer.lines[0].headline == "All ready"
    assert _labels(newer.positions) == ["Review result…", "Change…", "Check…"]


def test_calibration_name_without_a_known_method_or_time():
    assert calibration_name(None, None) == "Calibration"
    assert calibration_name("other-tool", "2026-01-02") == "other-tool, 2026-01-02"
    assert calibration_name("pose2sim", "2026-01-02T10:11:12+00:00").startswith(
        "Imported file, 2026-01-0")


def test_cameras_without_a_position():
    line, = _state(positions=_THREE).lines
    assert "the other 3 cameras" in line.detail
    assert _labels(line) == ["New calibration…", "Dismiss"]
    line, = _state(positions=replace(_ALL, cameras_covered=1, missing=("b", "c", "d"))).lines
    assert line.headline == "b, c, d have no position" and "at least two cameras" in line.detail
    assert _labels(line) == ["New calibration…"]


def test_buttons_report_their_action_and_cameras(qapp):
    steps = CaptureSteps()
    asked = []
    steps.requested.connect(lambda action, cameras: asked.append((action, cameras)))
    steps.show_state(_state(positions=_THREE, cameras=[_WITH, _LOST]))
    steps.resize(1000, 200)
    steps.show()
    qapp.processEvents()
    assert not [b for b in steps.findChildren(QPushButton) if b.text() == "Check…" and b.isVisible()]
    QTest.mouseClick(steps.details_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    for text in ("No video will come", "New calibration…", "Dismiss", "Missing videos…", "All timings…", "Change…",
                 "Check…"):
        button, = [b for b in steps.findChildren(QPushButton) if b.text() == text]
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert asked == [(Action.NO_VIDEO, ("3",)), *((action, ()) for action in (
        Action.OPEN_CALIBRATIONS, Action.DISMISS, Action.FIND_VIDEOS, Action.TIMING_DETAILS,
        Action.CHANGE_CALIBRATION, Action.CALIBRATE))]
    assert [b.text() for b in steps.findChildren(QPushButton) if b.property("primary")] == ["Find videos…"]


def test_names_are_shown_as_text(qapp):
    steps = CaptureSteps()
    steps.show_state(_state(positions=replace(_THREE, name="<i>x</i>", missing=("<b>cam</b>",))))
    text = " ".join(label.text() for label in steps.findChildren(QLabel))
    assert "&lt;b&gt;cam" in text and "&lt;i&gt;x" in text


def _luminance(colour):
    parts = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in QColor(colour).getRgbF()[:3]]
    return sum(weight * part for weight, part in zip((0.2126, 0.7152, 0.0722), parts))


@pytest.mark.parametrize("background", ["#ffffff", "#2d2d2d"])
def test_every_tone_can_be_read_in_a_light_and_a_dark_theme(qapp, background):
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Base, QColor(background))
    for tone in ("ok", "todo", "bad", "quiet", "busy"):
        low, high = sorted((_luminance(tone_colour(palette, tone)), _luminance(background)))
        assert (high + 0.05) / (low + 0.05) >= 4.5, tone


def test_the_colours_follow_a_changed_theme(qapp):
    steps = CaptureSteps()
    steps.show_state(_state(_NONE))
    for background in ("#2d2d2d", "#ffffff"):
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Base, QColor(background))
        steps.setPalette(palette)
        assert any(tone_colour(palette, "todo") in label.text() for label in steps.findChildren(QLabel))


def test_a_running_timing_has_no_button_and_leaves_the_others_alone(qapp):
    def state(percent, what="4 of 4 cameras · reading the videos"):
        return _state(_BRIEF, _NO_POSITIONS, running=("Timing…", what, percent))

    assert [(line.level, line.buttons == ()) for line in state(45).lines] == [("busy", True), ("todo", False)]
    assert not state(45).filled
    assert [line.level for line in _state(running=("Queued", "", None)).lines] == ["busy"]  # not "All ready"
    steps = CaptureSteps()
    steps.show_state(state(None))
    steps.show()
    bar, = steps.findChildren(QProgressBar)
    button = next(b for b in steps.findChildren(QPushButton) if b.text() == "Set camera positions…")
    assert not bar.isVisible()
    steps.show_state(state(45))
    assert bar.isVisible() and bar.value() == 45
    assert any("Timing… 45 %" in label.text() for label in steps.findChildren(QLabel))
    assert button is next(b for b in steps.findChildren(QPushButton) if b.text() == "Set camera positions…")
    steps.show_state(_state())
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert steps.findChildren(QProgressBar) == []
