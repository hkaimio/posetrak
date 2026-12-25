# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What is still to do for a capture, a line for each thing, and the rest behind "Details".

``page_state`` words what ``posetrak.db.capture_status`` and the look for missing videos found;
``CaptureSteps`` draws it. The words and their order are those of the phone's capture page. At most one button
of the whole page is filled: the next thing to do. State is carried by words and a symbol, never by colour
alone. A camera that cannot be used is a thing to do, but the other cameras stay usable.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from html import escape

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QMenu, QProgressBar, QPushButton, QToolButton, QVBoxLayout, QWidget,
)

from posetrak.db.capture_status import OLD_POLICY, CaptureStatus, PositionsStatus, TimingKind, TimingStatus
from posetrak.db.missing_videos import CaptureCamera, summary
from posetrak.sync.qualification_text import problem_words


class Action(Enum):
    FIND_VIDEOS = "find videos"
    NO_VIDEO = "no video will come"
    CHECK_FILES = "check files"
    FIND_TIMING = "find timing"
    MANUAL_TIMING = "manual timing"
    TIMING_DETAILS = "timing details"
    CALIBRATE = "calibrate"             # the window with the camera positions in use
    CHANGE_CALIBRATION = "change calibration"  # open or close the calibration panel
    OPEN_CALIBRATIONS = "open calibrations"    # open it
    REVIEW_RESULT = "review result"
    DISMISS = "dismiss"
    MANUAL_SYNC = "manual sync"  # of one camera
    REMOVE_SYNC = "remove manual sync"
    LEAVE_OUT = "leave out"
    USE_CAMERA = "use camera"


@dataclass(frozen=True)
class Button:
    label: str
    action: Action | None
    primary: bool = False
    disabled: str = ""  # why it cannot be used
    cameras: tuple[str, ...] = ()  # camera_instances.id of the cameras it is about
    menu: tuple[Button, ...] = ()  # what it offers instead of an action of its own


@dataclass(frozen=True)
class Line:
    level: str  # "todo", "bad" (something cannot be used), "ok", "quiet" or "busy" (goes on by itself)
    headline: str
    detail: str = ""
    buttons: tuple[Button, ...] = ()
    percent: int | None = field(default=None, compare=False)  # of a "busy" one


@dataclass(frozen=True)
class Detail:
    """A row behind "Details"."""

    title: str
    state: str
    facts: str = ""
    warning: str = ""  # an amber addition to the facts
    buttons: tuple[Button, ...] = ()


@dataclass(frozen=True)
class PageState:
    lines: tuple[Line, ...]
    videos: Detail
    timing: Detail
    positions: Detail
    cameras: tuple[Detail, ...] = ()  # below the timing: what a person said about single cameras

    @property
    def filled(self) -> bool:
        """Whether one of the lines has the filled button of the page."""
        return any(b.primary for line in self.lines for b in line.buttons)


def _grouped(pairs) -> dict:
    """{reason: what has it} of (what, reason) pairs."""
    groups: dict = {}
    for what, reason in pairs:
        groups.setdefault(reason, []).append(what)
    return groups


def _video_lines(cameras: list[CaptureCamera], unreadable: dict[str, str]) -> list[Line]:
    find = Button("Find videos…", Action.FIND_VIDEOS)
    lines = []
    for reason, group in _grouped((c, c.reason) for c in cameras if c.is_missing).items():
        names = ", ".join(c.label for c in group)
        lines.append(Line("todo", f"Video{'s' if len(group) > 1 else ''} of {names} missing", reason, (find, Button(
            "No video will come", Action.NO_VIDEO, cameras=tuple(c.camera_id for c in group)))))
    lines += [Line("todo", f"A further video of {c.label} is missing", c.reason, (find,))
              for c in cameras if c.lacks_file and not c.is_missing]
    lacking = {c.label for c in cameras if c.lacks_file}
    failed = _grouped((label, why) for label, why in unreadable.items() if label not in lacking)
    return lines + [Line("todo", f"File check of {', '.join(names)} failed", why,
                         (Button("Check files now", Action.CHECK_FILES),)) for why, names in failed.items()]


def _timing_lines(timing: TimingStatus, refusal: str, beacon: bool, missing: set[str]) -> list[Line]:
    if timing.kind is TimingKind.UNREADABLE:
        why = refusal or ("Made by an older version." if timing.format == OLD_POLICY else "")
        return [Line("bad", "The timing cannot be read", why, (Button("Find timing…", Action.FIND_TIMING),))]
    if not timing.cameras:
        return []
    if timing.kind is TimingKind.NONE:
        return [Line("todo", "No timing", "The pictures are not synchronised.",
                     (Button("Find timing…", Action.FIND_TIMING),))]
    if not timing.selected:
        return [Line("todo", "No timing selected", "The pictures use the oldest one.",
                     (Button("All timings…", Action.TIMING_DETAILS),))]
    again = (Button("Edit manually…", Action.MANUAL_TIMING) if timing.kind is TimingKind.MANUAL
             else Button("Time again…", Action.FIND_TIMING))
    untimed = _grouped(pair for pair in timing.untimed if pair[0] not in missing)
    return [Line("todo", f"{', '.join(names)} {'has' if len(names) == 1 else 'have'} no timing",
                 problem_words(code, len(names), beacon),
                 (again, _other_ways(names, timing.ids)) if timing.kind is TimingKind.WAND else (again,))
            for code, names in untimed.items()]


def _other_ways(labels: list[str], ids: dict[str, str]) -> Button:
    """What else can be done about cameras that the beacon or wand did not time."""
    one = len(labels) == 1
    return Button("Other ways", None, menu=tuple(
        Button(text, action, cameras=(ids.get(label, label),)) for label in labels for text, action in (
            ("Manual sync…" if one else f"Manual sync of {label}…", Action.MANUAL_SYNC),
            ("Leave out" if one else f"Leave {label} out", Action.LEAVE_OUT))))


def _camera_details(timing: TimingStatus) -> tuple[Detail, ...]:
    """A row for each camera with a manual sync or left out, with the way to take that back."""
    def buttons(camera):
        me = (camera.camera_id,)
        if camera.state == "left_out":
            return (Button(f"Use {camera.camera}", Action.USE_CAMERA, cameras=me),)
        change = (Button("Change…", Action.MANUAL_SYNC, cameras=me),) if camera.state != "beacon" else ()
        return (*change, Button("Remove", Action.REMOVE_SYNC, cameras=me)) if camera.moments else ()

    return tuple(Detail("", camera.camera, camera.words, buttons=buttons(camera)) for camera in timing.manual)


def _positions_lines(positions: PositionsStatus, dismissed: bool, panel_open: bool) -> list[Line]:
    if not positions.cameras:
        return []
    if positions.calibration_id is None:
        if positions.waiting_id:
            return [Line("todo", "No camera positions", "A new result is ready.",
                         (Button("Review result…", Action.REVIEW_RESULT),))]
        return [Line("todo", "No camera positions", "3D tracking needs them.", (Button(
            "Close" if panel_open else "Set camera positions…", Action.CHANGE_CALIBRATION),))]
    if not positions.missing or dismissed:
        return []
    covered, one = positions.cameras_covered, len(positions.missing) == 1
    buttons = (Button("New calibration…", Action.OPEN_CALIBRATIONS),)
    return [Line("todo", f"{', '.join(positions.missing)} {'has' if one else 'have'} no position",
                 "3D tracking needs at least two cameras with a position." if covered < 2
                 else f"3D tracking uses the other {covered} cameras.",
                 buttons if covered < 2 else (*buttons, Button("Dismiss", Action.DISMISS)))]


def _timing_detail(timing: TimingStatus, target: dict | None) -> Detail:
    count = f"{timing.cameras - len(timing.untimed)} of {timing.cameras} cameras"
    wand = timing.kind is TimingKind.WAND
    state = {TimingKind.NONE: "None", TimingKind.UNREADABLE: "Cannot be read",
             TimingKind.MANUAL: f"Manual sync · {count}"}.get(timing.kind) or timing.words or count
    facts = ""
    if target is not None:
        facts = f"Using {'beacon' if target['beacon'] else 'wand'}: {target['id']}"
        if target["surveyed"]:
            facts += f" · surveyed {target['surveyed'][:10]}"
    manual = timing.kind is TimingKind.MANUAL
    # Manual sync points are ignored while another kind of timing is in use.
    refused = ("" if timing.kind in (TimingKind.NONE, TimingKind.MANUAL) else "No effect while the capture uses "
               + ("beacon or wand timing." if wand else "another kind of timing."))
    return Detail("Timing", state, facts, buttons=(
        Button("Time again…" if wand else "Find timing…", Action.FIND_TIMING,
               disabled="" if timing.cameras else "This capture has no videos."),
        Button("Edit manually…" if manual else "Set manually…", Action.MANUAL_TIMING, disabled=refused),
        Button("All timings…", Action.TIMING_DETAILS)))


def _positions_detail(positions: PositionsStatus, panel_open: bool) -> Detail:
    change = Button("Close" if panel_open else "Change…", Action.CHANGE_CALIBRATION)
    if positions.calibration_id is None:
        return Detail("Camera positions", "None", buttons=(change,))
    facts = [f"fit error up to {positions.fit_px:.1f} px"] if positions.fit_px is not None else []
    facts += ["floor"] * bool(positions.floor) + ["a newer result is waiting"] * bool(positions.waiting_id)
    review = (Button("Review result…", Action.REVIEW_RESULT),) if positions.waiting_id else ()
    return Detail("Camera positions",
                  f"{positions.name} · {positions.cameras_covered} of {positions.cameras} cameras",
                  " · ".join(facts), "⚠ no floor" if positions.floor is False else "",
                  (*review, change, Button("Check…", Action.CALIBRATE)))


def page_state(status: CaptureStatus, *, refusal: str = "", dismissed: bool = False, panel_open: bool = False,
               cameras: list[CaptureCamera] | None = None, looking: bool = False,
               unreadable: dict[str, str] | None = None, export_problem: str = "",
               target: dict | None = None, running: tuple[str, str, int | None] | None = None) -> PageState:
    """What is still to do for a capture, in the order to do it, and what "Details" shows.

    Args:
        status: The state of its timing and camera positions.
        refusal: Why the pictures cannot be shown on the timing.
        dismissed: Whether the cameras without a position have been dismissed.
        panel_open: Whether the calibration panel is shown.
        cameras: How its cameras stand for a video; None while not known.
        looking: Whether that is being found out: the page does not say "All ready" before.
        unreadable: Camera label -> why the check of its file failed.
        export_problem: Why the export that was asked for failed.
        target: What the capture was timed with, as ``describe_target`` tells it; None if not known.
        running: State, what is done and percent of a timing that is being made: there is nothing to do about it.
    """
    timing, positions = status.timing, status.positions
    missing = {c.label for c in cameras or () if c.is_missing}
    # A camera left out of the timing is not tracked with, so nothing waits for its position either.
    placed = replace(positions, missing=tuple(label for label in positions.missing if label not in timing.left_out))
    lines = [*_video_lines(cameras or [], unreadable or {}),
             *([Line("busy", running[0], running[1], percent=running[2])] if running else
               _timing_lines(timing, refusal, target is None or target["beacon"], missing)),
             *_positions_lines(placed, dismissed, panel_open)]
    if export_problem:
        lines.append(Line("todo", "Not exported", export_problem))
    if not lines:
        lines = [Line("quiet", "Looking at the videos…") if looking else
                 Line("ok", "All ready", timing.aside.removeprefix(", ")) if timing.cameras else Line("quiet", "No videos")]
    # With the panel open its own button is the next thing to do.
    if lines[0].buttons and not (panel_open and lines[0].buttons[0].action is Action.CHANGE_CALIBRATION):
        first, *others = lines[0].buttons
        lines[0] = replace(lines[0], buttons=(replace(first, primary=True), *others))
    videos = Detail("Videos", summary(cameras) if cameras else f"{timing.cameras} cameras",
                    buttons=(Button("Missing videos…", Action.FIND_VIDEOS),))
    return PageState(tuple(lines), videos, _timing_detail(timing, target), _positions_detail(positions, panel_open),
                     _camera_details(timing))


_PRIMARY_STYLE = (
    "QPushButton { background-color: #1a66cc; color: white; border: 1px solid #1a66cc; "
    "border-radius: 4px; padding: 3px 12px; } "
    "QPushButton:hover { background-color: #1557ad; } "
    "QPushButton:focus { border: 2px solid #0b3d7a; } "
    "QPushButton:disabled { background-color: #9db7d9; border-color: #9db7d9; }")
# On a light and on a dark background, each with a contrast of at least 4.5 to it.
_TONES = {"ok": ("#17692f", "#6fcf8a"), "todo": ("#8a5300", "#f0b35a"), "bad": ("#a4161a", "#ff9a9a"),
          "quiet": ("#5c5c5c", "#ababab"), "busy": ("#5c5c5c", "#ababab")}
_GAP = 6  # pixels between the columns
_MARKS = {"todo": "⚠ To do", "bad": "✗", "ok": "✓", "quiet": "–", "busy": "…"}


def tone_colour(palette: QPalette, tone: str) -> str:
    """The colour of a tone ("ok", "todo", "bad" or "quiet") that can be read on the palette's background."""
    return _TONES[tone][palette.color(QPalette.ColorRole.Base).lightness() < 128]


def set_primary(button: QPushButton, primary: bool) -> None:
    """Draw *button* filled, as the next thing to do on the page, or plain."""
    button.setProperty("primary", primary)
    button.setStyleSheet(_PRIMARY_STYLE if primary else "")


class CaptureSteps(QFrame):
    """The lines of what is to do, and below them the rows of "Details" while they are open."""

    #: A button was pressed: its ``Action`` and the ids of the cameras it is about.
    requested = Signal(object, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state: PageState | None = None
        self.setObjectName("steps")
        self.setStyleSheet("QFrame#steps { background: palette(base); border: 1px solid palette(mid); "
                           "border-radius: 5px; }")
        self._title_width = self.fontMetrics().horizontalAdvance("Camera positions") * 5 // 4  # it is bold
        self.details_button = QToolButton()
        self.details_button.setText("Details")
        self.details_button.setCheckable(True)
        self.details_button.setArrowType(Qt.ArrowType.RightArrow)
        self.details_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_button.setStyleSheet("QToolButton { border: none; padding: 2px; }")
        self.details_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.details_button.toggled.connect(self._show_details)
        self._lines, self._details = QWidget(), QWidget()
        top = QHBoxLayout()
        top.addWidget(self._lines, 1)
        top.addWidget(self.details_button, 0, Qt.AlignmentFlag.AlignTop)
        self._details.hide()
        self._rows = QVBoxLayout(self._details)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(4)
        self._parts = [QWidget(), QWidget()]  # the rows above and below the widgets of the videos
        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background: palette(mid);")
        self._rows.addWidget(divider)
        for part in self._parts:
            self._rows.addWidget(part)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(8, 4, 6, 4)
        self._layout.setSpacing(4)
        self._layout.addLayout(top)
        self._layout.addWidget(self._details)

    def add_to_videos(self, widget: QWidget) -> None:
        """Show *widget* below the videos of "Details", from the column of the states on."""
        row = QHBoxLayout()
        row.setSpacing(_GAP)
        row.addSpacing(self._title_width + _GAP)
        row.addWidget(widget, 1)
        self._rows.insertLayout(self._rows.count() - 1, row)

    def show_state(self, state: PageState) -> None:
        before, self.state = self.state, state
        if before == state:  # but for a percent; the buttons stay, as one may be pressed just now
            return self._show_progress()
        self._lines = self._replaced(self._lines, [self._line(line) for line in state.lines])
        self._parts = [self._replaced(self._parts[0], [self._detail(state.videos)]),
                       self._replaced(self._parts[1], [
                           self._detail(d) for d in (state.timing, *state.cameras, state.positions)])]
        self._keep_height()

    def _show_details(self, shown: bool) -> None:
        self.details_button.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)
        self._details.setVisible(shown)
        self._keep_height()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:  # a row of the videos came, went or has another text
            self._keep_height()
        return super().event(event)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and self.state is not None:
            state, self.state = self.state, None
            self.show_state(state)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._keep_height()

    def _keep_height(self) -> None:
        """Never lower than the wrapped texts need at this width: a layout's own
        lowest height does not count their lines, and would cut them off."""
        self._layout.activate()
        self.setMinimumHeight(self._layout.totalHeightForWidth(self.width()))

    @staticmethod
    def _replaced(old: QWidget, rows: list[QHBoxLayout]) -> QWidget:
        """Put a widget with *rows* in the place of *old*, one of whose buttons may be the sender of this change."""
        new = QWidget()
        layout = QVBoxLayout(new)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        for row in rows:
            layout.addLayout(row)
        old.parentWidget().layout().replaceWidget(old, new)
        new.setVisible(not old.isHidden())  # now, not with the next event
        old.hide()
        old.setParent(None)
        old.deleteLater()
        return new

    def _text(self, html: str) -> QLabel:
        label = QLabel(html)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        return label

    def _coloured(self, text: str, tone: str) -> str:
        return f"<span style='color:{tone_colour(self.palette(), tone)}'>{escape(text)}</span>"

    def _said(self, line: Line) -> str:
        headline = line.headline if line.percent is None else f"{line.headline} {line.percent} %"
        return (f"{self._coloured(_MARKS[line.level], line.level)}&ensp;<b>{escape(headline)}"
                f"</b>&ensp;{self._coloured(line.detail, 'quiet')}")

    def _show_progress(self) -> None:
        for line in self.state.lines:
            if line.level == "busy":
                text, bar = self._busy
                text.setText(self._said(line))
                bar.setVisible(line.percent is not None)
                bar.setValue(line.percent or 0)

    def _line(self, line: Line) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(text := self._text(self._said(line)), 1)
        if line.level == "busy":
            self._busy = text, QProgressBar(textVisible=False)
            self._busy[1].setFixedSize(220, 10)
            row.addWidget(self._busy[1])
            self._show_progress()
        self._add_buttons(row, line.buttons)
        return row

    def _detail(self, detail: Detail) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(_GAP)
        title = QLabel(f"<b>{escape(detail.title)}</b>")
        title.setFixedWidth(self._title_width)
        facts = [self._coloured(text, tone) for text, tone in ((detail.facts, "quiet"), (detail.warning, "todo")) if text]
        text = self._text("<br>".join(filter(None, [escape(detail.state), " · ".join(facts)])))
        for label, stretch in ((title, 0), (text, 1)):
            label.setAlignment(Qt.AlignmentFlag.AlignTop)
            row.addWidget(label, stretch)
        self._add_buttons(row, detail.buttons)
        return row

    def _add_buttons(self, row: QHBoxLayout, buttons: tuple[Button, ...]) -> None:
        for spec in buttons:
            button = QPushButton(spec.label)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # arrow keys stay with the pictures
            set_primary(button, spec.primary)
            button.setEnabled(not spec.disabled)
            button.setToolTip(spec.disabled)
            if spec.menu:
                menu = QMenu(button)
                for item in spec.menu:
                    menu.addAction(item.label, lambda i=item: self.requested.emit(i.action, i.cameras))
                button.setMenu(menu)
            else:
                button.clicked.connect(lambda _checked=False, s=spec: self.requested.emit(s.action, s.cameras))
            row.addWidget(button)
