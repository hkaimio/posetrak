# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What the step strip and the message of the capture page say, and their buttons."""
from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QPushButton

from app.ui.capture_steps import Action, CaptureSteps, page_state
from posetrak.db.calibrations import calibration_name
from posetrak.db.capture_status import (
    CaptureStatus,
    PositionsStatus,
    SupportShares,
    TimingKind,
    TimingStatus,
    TrialSummary,
)

_WAND = TimingStatus(TimingKind.WAND, "w", "policy-time-map-v2",
                     SupportShares(0.115, 0.019, 0.866), True, 4, 4)
_NONE = TimingStatus(TimingKind.NONE, cameras=4)
_NO_POSITIONS = PositionsStatus(None, None, 0, 4, (), None, None, None)
_ALL = PositionsStatus("cal", "Wand, 2026-01-02", 4, 4, (), 3.14, True, None)
_THREE = replace(_ALL, cameras_covered=3, missing=("cam 4",))
_TRIAL = TrialSummary("t1", "Walk", 12.0, 30.0)


def _state(timing=_WAND, positions=_ALL, trials=(), **options):
    return page_state(CaptureStatus(timing, positions, tuple(trials)), **options)


def _labels(step):
    return [b.label for b in step.buttons]


def _primary(state):
    return [b.label for b in state.buttons() if b.primary]


@pytest.mark.parametrize("timing, positions, trials, options, primary, next_step", [
    (_NONE, _NO_POSITIONS, (), {}, ["Find timing from wand…"], "timing"),
    (replace(_WAND, selected=False), _ALL, (), {}, ["Details…"], "timing"),
    (replace(_NONE, kind=TimingKind.UNREADABLE), _ALL, (), {"refusal": "why"},
     ["Find timing from wand…"], "timing"),
    (_WAND, _NO_POSITIONS, (), {}, [], "positions"),  # the filled button is in the panel
    (_WAND, replace(_NO_POSITIONS, waiting_id="r"), (), {}, ["Review result…"], "positions"),
    (_WAND, _THREE, (), {}, ["New calibration…"], "positions"),
    (_WAND, _THREE, (), {"dismissed": True}, [], "trials"),
    (_WAND, _ALL, (), {}, [], "trials"),
    (_WAND, _ALL, (_TRIAL,), {}, [], "trials"),
])
def test_one_next_step_and_at_most_one_filled_button(
        timing, positions, trials, options, primary, next_step):
    state = _state(timing, positions, trials, **options)
    assert _primary(state) == primary
    assert [name for name in ("timing", "positions", "trials")
            if getattr(state, name).next] == [next_step]


def test_timing_step_words():
    wand = _state().timing
    assert wand.state == "✓ from wand"
    assert wand.facts == "wand seen 12 % · estimated 2 % · estimated, long gap 87 %"
    assert _labels(wand) == ["Details…", "Find again from wand…"]
    quick = _state(replace(_WAND, cameras_timed=3, cameras=5, words="Ready · quick · 3 of 5 cameras")).timing
    assert quick.state == "⚠ Ready · quick · 3 of 5 cameras"
    shares = SupportShares(0.3, 0.0, 0.0, quick=0.7)
    assert _state(replace(_WAND, support=shares)).timing.facts == "wand seen 30 % · quick 70 %"
    tiny = replace(_WAND, support=SupportShares(0.999, 0.001, 0.0))
    assert _state(tiny).timing.facts == "wand seen 100 % · estimated <1 %"

    none = _state(_NONE).timing
    assert none.state == "not found yet"
    assert _labels(none) == ["Find timing from wand…", "Set manually…", "Details…"]

    manual = _state(replace(_NONE, kind=TimingKind.MANUAL, cameras_timed=3)).timing
    assert (manual.state, manual.facts, manual.tone) == (
        "⚠ set manually", "3 of 4 cameras connected", "warn")
    assert _labels(manual) == ["Edit manually…", "Find from wand instead…",
                               "Details…"]

    partial = _state(replace(_WAND, cameras_timed=3)).timing
    assert partial.state == "⚠ 3 of 4 cameras"

    old = replace(_NONE, kind=TimingKind.UNREADABLE, format="policy-time-map-v1")
    assert (_state(old).timing.state, _state(old).timing.facts) == (
        "✗ cannot be read", "Made by an older version.")

    empty = _state(replace(_NONE, cameras=0)).timing
    assert empty.state == "no videos"
    assert empty.buttons[0].disabled == "This capture has no videos."


def test_positions_step_words():
    step = _state(positions=_THREE).positions
    assert step.state == "⚠ 3 of 4 cameras"
    assert step.facts == "Wand, 2026-01-02 · fit error up to 3.1 px · floor"
    assert _labels(step) == ["Change…", "Details…"]
    opened = _state(positions=_THREE, panel_open=True).positions
    assert _labels(opened) == ["Close", "Details…"]
    flat = _state(positions=replace(_ALL, floor=False, fit_px=None)).positions
    assert (flat.state, flat.facts, flat.warning) == (
        "✓ 4 of 4 cameras", "Wand, 2026-01-02", "⚠ no floor")
    newer = _state(positions=replace(_ALL, waiting_id="r")).positions
    assert newer.facts.endswith("a newer result is waiting")
    assert _labels(newer) == ["Change…", "Details…", "Review result…"]
    assert not any(b.primary for b in newer.buttons)


def test_calibration_name_without_a_known_method_or_time():
    assert calibration_name(None, None) == "Calibration"
    assert calibration_name("other-tool", "2026-01-02") == "other-tool, 2026-01-02"
    assert calibration_name("pose2sim", "2026-01-02T10:11:12+00:00").startswith(
        "Imported file, 2026-01-0")


def test_message_names_the_missing_cameras():
    message = _state(positions=_THREE).message
    assert message.headline == "cam 4 is not in the calibration in use."
    assert "the other 3 cameras" in message.detail
    assert [b.label for b in message.buttons] == ["New calibration…", "Dismiss"]
    assert _state(positions=_THREE, dismissed=True).message is None
    assert _state(positions=_THREE, dismissed=True).positions.state.startswith("⚠")
    one = replace(_ALL, cameras_covered=1, missing=("b", "c", "d"))
    message = _state(positions=one).message
    assert "at least two cameras" in message.detail
    assert [b.label for b in message.buttons] == ["New calibration…"]
    # A timing that cannot be shown is said first.
    assert _state(positions=_THREE, refusal="why").message.headline == "why"


def test_trials_step_words():
    assert _state(_NONE).trials.facts == "Needs timing."
    assert _state(positions=_NO_POSITIONS).trials.facts == (
        "Tracking also needs camera positions.")
    assert "New trial" in _state().trials.facts
    one = _state(trials=[_TRIAL]).trials
    assert (one.state, one.facts) == ("1 trial", "Walk · 12.000–30.000 s")
    assert _labels(one) == ["Open Walk"]
    many = _state(trials=[_TRIAL, TrialSummary("t2", "Run" * 30, None, None)]).trials
    assert many.state == "2 trials" and many.facts.endswith("1 more")
    assert [key for key, _ in many.buttons[0].choices] == ["t1", "t2"]
    assert _state(_NONE, trials=[_TRIAL]).trials.facts.endswith("A new trial needs timing.")


def test_buttons_report_their_action(qapp):
    steps = CaptureSteps()
    asked = []
    steps.requested.connect(lambda action, trial: asked.append((action, trial)))
    steps.show_state(_state(positions=_THREE, trials=[_TRIAL]))
    steps.resize(1000, 200)
    steps.show()
    qapp.processEvents()
    for text in ("Details…", "Change…", "New calibration…", "Dismiss", "Open Walk"):
        for button in [b for b in steps.findChildren(QPushButton) if b.text() == text]:
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert asked == [(Action.TIMING_DETAILS, ""), (Action.CALIBRATE, ""),
                     (Action.CHANGE_CALIBRATION, ""), (Action.OPEN_CALIBRATIONS, ""),
                     (Action.DISMISS, ""), (Action.OPEN_TRIAL, "t1")]
    filled = [b.text() for b in steps.findChildren(QPushButton) if b.property("primary")]
    assert filled == ["New calibration…"]

    steps.show_state(_state(trials=[_TRIAL, replace(_TRIAL, trial_id="t2", name="R & D")]))
    qapp.processEvents()
    button, = [b for b in steps.findChildren(QPushButton) if b.text() == "Open trial…"]
    button.menu().actions()[1].trigger()
    assert asked[-1] == (Action.OPEN_TRIAL, "t2")


def test_names_are_shown_as_text(qapp):
    steps = CaptureSteps()
    steps.show_state(_state(positions=replace(_THREE, missing=("<b>cam</b>",)),
                            trials=[replace(_TRIAL, name="<i>x</i>")]))
    text = " ".join(label.text() for label in steps.findChildren(QLabel))
    assert "&lt;b&gt;cam" in text and "&lt;i&gt;x" in text
