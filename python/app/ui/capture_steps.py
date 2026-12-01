# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The three steps of the work on a capture: a strip of boxes and a message below it.

``page_state`` words what ``posetrak.db.capture_status`` found; ``CaptureSteps``
draws it. At most one button of the whole page is filled: the next thing to do.
State is carried by words and a symbol, never by colour alone: amber text means
the user may need to act, red that something cannot be used.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, replace
from enum import Enum
from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

from posetrak.db.capture_status import (
    OLD_POLICY,
    CaptureStatus,
    PositionsStatus,
    TimingKind,
    TimingStatus,
)


class Action(Enum):
    FIND_TIMING = "find timing"
    MANUAL_TIMING = "manual timing"
    TIMING_DETAILS = "timing details"
    CALIBRATE = "calibrate"
    REVIEW_RESULT = "review result"
    OPEN_TRIAL = "open trial"
    DISMISS = "dismiss"


@dataclass(frozen=True)
class Button:
    label: str
    action: Action
    primary: bool = False
    disabled: str = ""  # why it cannot be used
    trial_id: str = ""
    # Of "Open trial…" with several trials: (trial id, name) of each.
    choices: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Step:
    title: str
    state: str
    facts: str
    buttons: tuple[Button, ...] = ()
    tone: str = ""  # of the state: "ok", "warn", "bad" or neutral
    warning: str = ""  # an amber addition to the facts
    next: bool = False


@dataclass(frozen=True)
class Message:
    headline: str
    detail: str = ""
    tone: str = "warn"  # "warn" or "bad"
    buttons: tuple[Button, ...] = ()


@dataclass(frozen=True)
class PageState:
    timing: Step
    positions: Step
    trials: Step
    message: Message | None = None

    def buttons(self) -> list[Button]:
        steps = (self.timing, self.positions, self.trials)
        return [b for part in (*steps, self.message) if part is not None for b in part.buttons]


_FINE, _ATTENTION = "✓", "⚠"
_METHODS = {
    "wand-video-candidate": "Wand",
    "moving-box-anchor": "Box video",
    "rig-anchor": "Rig",
    "reanchor": "Stage markers",
    "pose2sim": "Imported file",
    "auto-sift": "Control points and markers",
}


def calibration_name(method: str | None, calibrated_at: str | None) -> str:
    """Method and local date and time of a calibration, as far as they are stored."""
    name = _METHODS.get(method, method or "Calibration")
    when = calibrated_at or ""
    try:
        stamp = datetime.datetime.fromisoformat(when.replace("Z", "+00:00"))
    except ValueError:
        pass
    else:
        if len(when) > 10:  # a bare date has no time of day to show
            stamp = stamp.astimezone() if stamp.tzinfo else stamp
            when = stamp.strftime("%Y-%m-%d %H:%M")
    return f"{name}, {when}" if when else name


def _mark(fine: bool) -> str:
    return _FINE if fine else _ATTENTION


def _percent(share: float) -> str:
    return "<1 %" if 0 < share < 0.005 else f"{share:.0%}".replace("%", " %")


def _timing_step(timing: TimingStatus) -> Step:
    find = Button("Find timing from wand…", Action.FIND_TIMING)
    again = Button("Find again from wand…", Action.FIND_TIMING)
    details = Button("Details…", Action.TIMING_DETAILS)
    if timing.kind is TimingKind.UNREADABLE:
        facts = ("Made by an older version." if timing.format == OLD_POLICY
                 else "See the message below.")
        return Step("Timing", "✗ cannot be read", facts,
                    (replace(find, primary=True), details), tone="bad")
    if not timing.cameras:
        why = "This capture has no videos."
        return Step("Timing", "no videos", why, (replace(find, disabled=why), details))
    if timing.kind is TimingKind.NONE:
        return Step("Timing", "not found yet",
                    "Pictures are not synchronised; each has its own slider.",
                    (replace(find, primary=True),
                     Button("Set manually…", Action.MANUAL_TIMING), details))
    every = timing.cameras_timed >= timing.cameras
    count = f"{timing.cameras_timed} of {timing.cameras} cameras"
    if timing.kind is TimingKind.MANUAL:
        return Step("Timing", f"{_mark(every)} set manually",
                    f"{count} connected",
                    (Button("Edit manually…", Action.MANUAL_TIMING),
                     Button("Find from wand instead…", Action.FIND_TIMING), details),
                    tone="ok" if every else "warn")
    if not timing.selected:
        return Step("Timing", "⚠ not selected",
                    "The pictures use the oldest timing. Select one under “Details…”.",
                    (replace(details, primary=True), again), tone="warn")
    shares = timing.support
    facts = "" if shares is None else " · ".join(
        f"{words} {_percent(share)}" for words, share in (
            ("wand seen", shares.observed), ("estimated", shares.predicted),
            ("estimated, long gap", shares.unqualified)) if share > 0)
    return Step("Timing", "✓ from wand" if every else f"⚠ {count}", facts,
                (details, again), tone="ok" if every else "warn")


def _positions_step(positions: PositionsStatus) -> Step:
    review = Button("Review result…", Action.REVIEW_RESULT)
    new = Button("New calibration…", Action.CALIBRATE)
    if positions.calibration_id is None:
        if positions.waiting_id:
            return Step("Camera positions", "result ready",
                        "A new calibration is saved. This capture is unchanged until you use it.",
                        (review, new))
        return Step("Camera positions", "no calibration", "Make a new one, or import one.", (new,))
    covered, cameras = positions.cameras_covered, positions.cameras
    every = covered >= cameras
    facts = [calibration_name(positions.method, positions.calibrated_at)]
    if positions.fit_px is not None:
        facts.append(f"fit error up to {positions.fit_px:.1f} px")
    if positions.floor:
        facts.append("floor")
    if positions.waiting_id:
        facts.append("a newer result is waiting")
    buttons = (Button("Details and change…", Action.CALIBRATE),)
    return Step("Camera positions",
                f"{_mark(every)} {covered} of {cameras} cameras",
                " · ".join(facts), buttons + ((review,) if positions.waiting_id else ()),
                tone="ok" if every else "warn",
                warning="⚠ no floor" if positions.floor is False else "")


def _short(name: str, length: int = 30) -> str:
    return name if len(name) <= length else name[:length - 1] + "…"


def _trials_step(status: CaptureStatus, timed: bool, placed: bool) -> Step:
    trials = status.trials
    if not trials:
        facts = ("Needs timing." if not timed
                 else "Tracking also needs camera positions." if not placed
                 else "Mark a start and an end below, then “New trial…”.")
        return Step("Trials", "none yet" if timed else "none", facts)
    first = trials[0]
    facts = _short(first.name, 40)
    if first.start_s is not None and first.end_s is not None:
        facts += f" · {first.start_s:.3f}–{first.end_s:.3f} s"
    if len(trials) > 1:
        facts += f" · {len(trials) - 1} more"
    if not timed:
        facts += ". A new trial needs timing."
    if len(trials) == 1:
        button = Button(f"Open {_short(first.name)}", Action.OPEN_TRIAL, trial_id=first.trial_id)
    else:
        button = Button("Open trial…", Action.OPEN_TRIAL,
                        choices=tuple((t.trial_id, t.name) for t in trials))
    return Step("Trials", f"{len(trials)} trial{'' if len(trials) == 1 else 's'}", facts, (button,))


def _missing_message(positions: PositionsStatus, primary: bool) -> Message:
    names = ", ".join(positions.missing)
    one = len(positions.missing) == 1
    headline = f"{names} {'is' if one else 'are'} not in the calibration in use."
    covered = positions.cameras_covered
    buttons = [Button("New calibration…", Action.CALIBRATE, primary=primary)]
    if covered < 2:
        detail = ("3D tracking needs at least two cameras with a position. Make a new "
                  "calibration with every camera, or change to another one.")
    else:
        detail = (f"3D tracking uses the other {covered} cameras; {names} "
                  f"{'gives' if one else 'give'} pictures and 2D detection only. Make a new "
                  "calibration with every camera, change to another one, or continue with "
                  f"{covered} cameras.")
        buttons.append(Button("Dismiss", Action.DISMISS))
    return Message(headline, detail, buttons=tuple(buttons))


def page_state(status: CaptureStatus, *, refusal: str = "", dismissed: bool = False) -> PageState:
    """What the strip and the message say about *status*.

    *refusal* is why the pictures cannot be shown on the timing; *dismissed* hides
    the message about cameras the calibration in use does not place.
    """
    positions = status.positions
    timing_step = _timing_step(status.timing)
    timed = status.timing.kind is TimingKind.MANUAL or (
        status.timing.kind is TimingKind.WAND and status.timing.selected)
    placed = positions.cameras_covered >= 2
    positions_step = _positions_step(positions)
    trials_step = _trials_step(status, timed, placed)
    partial = positions.calibration_id is not None and positions.missing and not dismissed
    message = None
    if refusal:
        message = Message(refusal, tone="bad")
    elif timed and partial:
        message = _missing_message(positions, primary=placed)

    if not timed:
        timing_step = replace(timing_step, next=True)
    elif not placed:
        wanted = Action.REVIEW_RESULT if positions.waiting_id else Action.CALIBRATE
        positions_step = replace(positions_step, next=True, buttons=tuple(
            replace(b, primary=b.action is wanted) for b in positions_step.buttons))
    elif message is not None and not refusal:
        positions_step = replace(positions_step, next=True)  # its button is in the message
    else:
        trials_step = replace(trials_step, next=True)
    return PageState(timing_step, positions_step, trials_step, message)


_PRIMARY_STYLE = (
    "QPushButton { background-color: #1a66cc; color: white; border: 1px solid #1a66cc; "
    "border-radius: 4px; padding: 3px 12px; } "
    "QPushButton:hover { background-color: #1557ad; } "
    "QPushButton:focus { border: 2px solid #0b3d7a; } "
    "QPushButton:disabled { background-color: #9db7d9; border-color: #9db7d9; }")
_TONES = {"ok": "#17692f", "warn": "#8a5300", "bad": "#a4161a"}


def set_primary(button: QPushButton, primary: bool) -> None:
    """Draw *button* filled, as the next thing to do on the page, or plain."""
    button.setProperty("primary", primary)
    button.setStyleSheet(_PRIMARY_STYLE if primary else "")


def _coloured(text: str, tone: str) -> str:
    colour = _TONES.get(tone)
    return f"<span style='color:{colour}'>{escape(text)}</span>" if colour else escape(text)


def _wrapped(html: str) -> QLabel:
    label = QLabel(html)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setWordWrap(True)
    return label


class CaptureSteps(QWidget):
    """The step boxes side by side, and the message below them when there is one."""

    #: A button was pressed: its ``Action`` and the trial id it is about, or "".
    requested = Signal(object, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state: PageState | None = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(6, 4, 6, 4)
        self._content: QWidget | None = None

    def show_state(self, state: PageState) -> None:
        self.state = state
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        strip = QHBoxLayout()
        strip.setSpacing(6)
        for number, step in enumerate((state.timing, state.positions, state.trials), 1):
            strip.addWidget(self._box(number, step), 1)
        layout.addLayout(strip)
        if state.message is not None:
            layout.addWidget(self._message(state.message))
        old, self._content = self._content, content
        if old is not None:  # one of its buttons may be the sender of this change
            old.hide()
            old.setParent(None)
            old.deleteLater()
        self._layout.addWidget(content)
        content.show()
        self._keep_height()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._keep_height()

    def _keep_height(self) -> None:
        """Never lower than the wrapped texts need at this width: a layout's own
        lowest height does not count their lines, and would cut them off."""
        self._layout.activate()
        self.setMinimumHeight(self._layout.totalHeightForWidth(self.width()))

    def _box(self, number: int, step: Step) -> QFrame:
        box = QFrame()
        box.setObjectName("step")
        border = "2px solid #1a66cc" if step.next else "1px solid palette(mid)"
        box.setStyleSheet(
            f"QFrame#step {{ background: palette(base); border: {border}; border-radius: 5px; }}")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(8, 3, 8, 5)
        layout.setSpacing(2)
        layout.addWidget(_wrapped(
            f"{number}&ensp;<b>{escape(step.title)}</b>&ensp;{_coloured(step.state, step.tone)}"))
        facts = escape(step.facts)
        if step.warning:
            facts += " · " + _coloured(step.warning, "warn")
        layout.addWidget(_wrapped(facts))
        layout.addStretch()
        layout.addLayout(self._buttons(step.buttons))
        return box

    def _message(self, message: Message) -> QFrame:
        bar = QFrame()
        bar.setObjectName("message")
        background, border = (("#fdecec", "#d98b8b") if message.tone == "bad"
                              else ("#fff6e0", "#e2b65c"))
        bar.setStyleSheet(
            f"QFrame#message {{ background: {background}; border: 1px solid {border}; "
            "border-radius: 5px; } QFrame#message QLabel { color: #1b1b1b; }")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 3, 8, 3)
        text = (f"<b>{escape(message.headline)}</b> {escape(message.detail)}" if message.detail
                else escape(message.headline))
        layout.addWidget(_wrapped(text), 1)
        if message.buttons:
            layout.addLayout(self._buttons(message.buttons))
        return bar

    def _buttons(self, buttons: tuple[Button, ...]) -> QHBoxLayout:
        row = QHBoxLayout()
        for spec in buttons:
            button = QPushButton(spec.label.replace("&", "&&"))
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # arrow keys stay with the pictures
            set_primary(button, spec.primary)
            button.setEnabled(not spec.disabled)
            button.setToolTip(spec.disabled)
            if spec.choices:
                menu = QMenu(button)
                for trial_id, name in spec.choices:
                    menu.addAction(name.replace("&", "&&")).triggered.connect(
                        lambda _checked=False, key=trial_id: self.requested.emit(
                            Action.OPEN_TRIAL, key))
                button.setMenu(menu)
            else:
                button.clicked.connect(
                    lambda _checked=False, s=spec: self.requested.emit(s.action, s.trial_id))
            row.addWidget(button)
        row.addStretch()
        return row
