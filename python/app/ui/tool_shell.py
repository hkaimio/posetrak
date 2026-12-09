# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""tool_shell.py — the window every marker tool is built on.

A :class:`ToolWindow` is a non-modal window with a settings column on the left, a camera pane in the centre
(:class:`CameraStage`: one camera, one camera with thumbnails, or a grid), a legend strip above it, a one-line
answer to the area query under it, a time strip with coverage bands, a status line and a run bar. A tool fills
the parts; the shell owns the layout and the interaction rules, which are the dot view's: wheel zooms at the
cursor, drag pans, double-click fits.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app.ui.image_view import area_radius_img, fit_across, slid_view, wheel_view
from app.ui.timeline_nav import ruler_ticks

LAYOUTS = ("one", "one + thumbnails", "grid")
THUMB_HEIGHT_FRACTION = 0.2         # the thumbnail row's share of the pane height
BAND_COLOURS = {"dots": "#40b070", "pose": "#5090d0", "mask": "#c08040"}     # by what the band shows
SIDE_WIDTH = 340                    # the settings column
ERROR_COLOUR = "#c00000"            # text that says what blocks Run
CUSTOM_RANGE = "Custom"
PROGRESS_MIN_SHARE = 0.05           # "left" is shown once this share of the work is done


# ---------------------------------------------------------------------------------------------------------
# Pure rules
# ---------------------------------------------------------------------------------------------------------


def fit_rect(w: float, h: float, box: QRectF) -> QRectF:
    """The largest *w* x *h* aspect rectangle centred in *box*."""
    k = min(box.width() / max(w, 1e-9), box.height() / max(h, 1e-9))
    return QRectF(box.x() + (box.width() - w * k) / 2, box.y() + (box.height() - h * k) / 2, w * k, h * k)


def grid_shape(n: int, width: float, height: float, aspect: float) -> tuple[int, int]:
    """(rows, columns) for *n* pictures of *aspect* (width / height) that leave the least unused area in a pane."""
    best = (n, 1)
    best_area = -1.0
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        cell_w, cell_h = width / cols, height / rows
        area = min(cell_w, cell_h * aspect) * min(cell_h, cell_w / aspect)
        if area > best_area + 1e-9:
            best, best_area = (rows, cols), area
    return best


def stage_cells(mode: str, n: int, focus: int, width: float, height: float, aspect: float) -> list[QRectF]:
    """The cell of each of *n* cameras in a pane of width x height; a camera with an empty cell is not shown.
    ``one``: only *focus*; ``one + thumbnails``: *focus* large over a row of the others; ``grid``: all."""
    empty = QRectF()
    if n == 0:
        return []
    if mode == "grid":
        rows, cols = grid_shape(n, width, height, aspect)
        cw, ch = width / cols, height / rows
        return [QRectF((i % cols) * cw, (i // cols) * ch, cw, ch) for i in range(n)]
    if mode == "one" or n == 1:
        return [QRectF(0, 0, width, height) if i == focus else empty for i in range(n)]
    th = height * THUMB_HEIGHT_FRACTION
    others = [i for i in range(n) if i != focus]
    cells = [empty] * n
    cells[focus] = QRectF(0, 0, width, height - th)
    for k, i in enumerate(others):
        cells[i] = QRectF(k * width / len(others), height - th, width / len(others), th)
    return cells


def format_clock(seconds: float) -> str:
    """``1:42`` for 102 s; ``1:02:03`` from an hour."""
    s = int(max(seconds, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def progress_text(elapsed: float, done: float, preparing: str = "") -> str:
    """``1:42 elapsed · about 1:10 left``; "left" only once :data:`PROGRESS_MIN_SHARE` of the work is done
    (before that the *preparing* text, if any)."""
    text = f"{format_clock(elapsed)} elapsed"
    if done >= PROGRESS_MIN_SHARE:
        text += f" · about {format_clock(elapsed * (1 - done) / done)} left"
    elif preparing:
        text += f" · {preparing}"
    return text


def band_rects(bands: list[Band], t0: float, t1: float, width: float, row_h: float) -> list[tuple[QRectF, Band]]:
    """Rectangles of every band's spans on a strip showing [t0, t1] over *width* pixels, one row per band;
    spans outside the range are clipped away."""
    out = []
    span = max(t1 - t0, 1e-9)
    for row, band in enumerate(bands):
        for a, b in band.spans:
            a, b = max(a, t0), min(b, t1)
            if b > a:
                out.append((QRectF((a - t0) / span * width, row * row_h, (b - a) / span * width, row_h), band))
    return out


# ---------------------------------------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------------------------------------


@dataclass
class Band:
    """A named coverage band of the time strip: where a run the tool uses has data."""

    name: str
    spans: list[tuple[float, float]]
    colour: str = "#5090d0"
    others: list[tuple[float, float]] = field(default_factory=list)     # where other runs have data, drawn faintly


class ElidedLabel(QLabel):
    """A one-line label that shortens its text with an ellipsis to the width it is given instead of widening the
    window. :meth:`text` is the whole text; the tooltip is the one set, else the whole text where it is cut."""

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.error = False                  # drawn in red: something the user has to put right
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def minimumSizeHint(self) -> QSize:
        return QSize(24, super().sizeHint().height())

    def sizeHint(self) -> QSize:
        return QSize(120, super().sizeHint().height())

    def _shown(self) -> str:
        return QFontMetrics(self.font()).elidedText(self.text(), Qt.ElideRight, max(self.width() - 2 * self.margin(), 1))

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setPen(QColor(ERROR_COLOUR) if self.error else self.palette().windowText().color())
        p.drawText(self.contentsRect(), int(self.alignment()) | Qt.AlignVCenter, self._shown())

    def event(self, e) -> bool:
        if e.type() == QEvent.ToolTip and not self.toolTip() and self._shown() != self.text():
            QToolTip.showText(e.globalPos(), self.text(), self)
            return True
        return super().event(e)


class ProgressLine(QLabel):
    """``1:42 elapsed · about 1:10 left``, ticking every second while running."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__()
        self._clock, self._start, self._done, self._preparing = clock, None, 0.0, ""
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.tick)

    def start(self) -> None:
        self._start, self._done, self._preparing = self._clock(), 0.0, ""
        self.tick()
        self._timer.start()

    def set_done(self, share: float, preparing: str = "") -> None:
        self._done, self._preparing = share, preparing
        self.tick()

    def stop(self) -> None:
        self._timer.stop()
        self._start = None

    def tick(self) -> None:
        if self._start is not None:
            self.setText(progress_text(self._clock() - self._start, self._done, self._preparing))


class LegendStrip(QWidget):
    """One chip per class: colour swatch, name and count; a click hides or shows the class."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.classes: list[tuple[str, str, int]] = []
        self.hidden: set[str] = set()
        self._chips: list[tuple[QRectF, str]] = []
        self.setFixedHeight(22)

    def set_classes(self, classes: list[tuple[str, str, int]], hidden: set[str] | None = None) -> None:
        """*classes*: (name, colour, count) in the order shown; *hidden* replaces the hidden set when given."""
        self.classes = list(classes)
        if hidden is not None:
            self.hidden = set(hidden)
        self.update()

    def toggle(self, name: str) -> None:
        self.hidden ^= {name}
        self.update()
        self.changed.emit()

    def _layout(self) -> list[tuple[QRectF, str]]:
        fm = QFontMetrics(self.font())
        x, out = 4.0, []
        for name, _colour, count in self.classes:
            w = 18 + fm.horizontalAdvance(f"{name} {count}")
            out.append((QRectF(x, 2, w, self.height() - 4), name))
            x += w + 8
        return out

    def mousePressEvent(self, e) -> None:
        for rect, name in self._layout():
            if rect.contains(e.position()):
                self.toggle(name)
                return

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1c1c1c"))
        rects = self._chips = self._layout()
        for (rect, name), (_, colour, count) in zip(rects, self.classes):
            off = name in self.hidden
            p.setPen(QPen(QColor(colour), 2))
            p.setBrush(Qt.NoBrush if off else QColor(colour))
            p.drawEllipse(QPointF(rect.x() + 7, rect.center().y()), 5, 5)
            p.setPen(QColor("#808080" if off else "#e0e0e0"))
            p.drawText(rect.adjusted(16, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, f"{name} {count}")


class TimeStrip(QWidget):
    """The time axis of a tool: exact range fields, the playhead and coverage bands (one row per named band)."""

    range_changed = Signal(float, float)
    playhead_moved = Signal(float)
    handle_dragged = Signal(float)          # time of the range line being dragged
    ROW_H = 14
    RULER_H = 16

    def __init__(self) -> None:
        super().__init__()
        self._base = (0.0, 1.0)
        self.range = (0.0, 1.0)
        self.playhead = 0.0
        self.bands: list[Band] = []
        self.marks: list[tuple[str, float, float]] = []     # named stretches shown above the bands (the trials)
        self.start_box, self.end_box = QDoubleSpinBox(), QDoubleSpinBox()
        for box in (self.start_box, self.end_box):
            box.setDecimals(3)
            box.setSuffix(" s")
            box.setMaximum(1e9)
            box.setButtonSymbols(QAbstractSpinBox.NoButtons)
            box.setFixedWidth(box.fontMetrics().horizontalAdvance("9999,999 s") + 20)    # room for what is typed
            box.editingFinished.connect(self._typed)
        self.canvas = _StripCanvas(self)
        self.choice = QComboBox()           # the ranges worth choosing (the trials), then Custom
        self.choice.setToolTip("Range: a trial, or Custom for the times typed or dragged")
        self.choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.choice.setMinimumContentsLength(20)
        self.choice.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.choice.addItem(CUSTOM_RANGE, None)
        self.choice.activated.connect(self._picked)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        column.addWidget(self.canvas)
        row = QHBoxLayout()                 # under the strip, so the strip has the whole width
        row.addWidget(self.choice, 1)
        row.addWidget(self.start_box)
        row.addWidget(QLabel("–"))
        row.addWidget(self.end_box)
        column.addLayout(row)

    @property
    def limits(self) -> tuple[float, float]:
        """The time the strip shows: what the tool gave, widened to hold every mark and band."""
        times = [t for _n, a, b in self.marks for t in (a, b)] + [t for band in self.bands for sp in band.spans
                                                                 for t in sp]
        return min([self._base[0], *times]), max([self._base[1], *times])

    def set_limits(self, t0: float, t1: float) -> None:
        self._base = (t0, t1)
        self.canvas.update()

    def set_marks(self, marks: list[tuple[str, float, float]]) -> None:
        """Name stretches of the time (the trials) in a row above the bands."""
        self.marks = list(marks)
        self._fit_height()

    def _fit_height(self) -> None:
        rows = max(len(self.bands), 1) + bool(self.marks)
        self.canvas.setFixedHeight(self.RULER_H + self.ROW_H * rows + 2)
        self.canvas.update()

    def set_range(self, t0: float, t1: float, emit: bool = False) -> None:
        self.range = (t0, t1)
        for box, v in ((self.start_box, t0), (self.end_box, t1)):
            box.blockSignals(True)
            box.setValue(v)
            box.blockSignals(False)
        self.canvas.update()
        self._show_choice()
        if emit:
            self.range_changed.emit(t0, t1)

    def set_choices(self, entries: list[tuple[str, tuple[float, float], bool]]) -> None:
        """The ranges to choose from as (text, (start, end), enabled); Custom is always the last. The entry that
        is the current range is shown as chosen."""
        self.choice.blockSignals(True)
        self.choice.clear()
        for text, rng, enabled in entries:
            self.choice.addItem(text, rng)
            if not enabled:
                self.choice.model().item(self.choice.count() - 1).setEnabled(False)
        self.choice.addItem(CUSTOM_RANGE, None)
        widest = max((self.choice.fontMetrics().horizontalAdvance(t) for t, _r, _e in entries), default=0)
        self.choice.view().setMinimumWidth(widest + 40)
        self.choice.blockSignals(False)
        self._show_choice()

    def _show_choice(self) -> None:
        """Select the entry whose range is the current one, else Custom."""
        self.choice.blockSignals(True)
        self.choice.setCurrentIndex(self.choice.count() - 1)
        for i in range(self.choice.count() - 1):
            rng = self.choice.itemData(i)
            if rng is not None and abs(rng[0] - self.range[0]) < 5e-4 and abs(rng[1] - self.range[1]) < 5e-4:
                self.choice.setCurrentIndex(i)
                break
        self.choice.blockSignals(False)

    def _picked(self, index: int) -> None:
        rng = self.choice.itemData(index)
        if rng is None:
            return
        self.set_range(*rng, emit=True)
        self.set_playhead(rng[0])
        self.playhead_moved.emit(rng[0])

    def set_playhead(self, t: float) -> None:
        self.playhead = t
        self.canvas.update()

    def set_bands(self, bands: list[Band]) -> None:
        self.bands = list(bands)
        self._fit_height()

    def _typed(self) -> None:
        # a box still showing the rounded current value keeps the exact one (focus leaving a field must not round it)
        a, b = (old if abs(box.value() - old) < 0.0005 else box.value()
                for box, old in ((self.start_box, self.range[0]), (self.end_box, self.range[1])))
        a, b = sorted((a, b))
        self.set_range(a, b, emit=True)


class _StripCanvas(QWidget):
    def __init__(self, strip: TimeStrip) -> None:
        super().__init__()
        self.strip = strip
        self._drag: int | None = None            # the range line being dragged: 0 start, 1 end
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(TimeStrip.RULER_H + TimeStrip.ROW_H + 2)

    def _t(self, x: float) -> float:
        t0, t1 = self.strip.limits
        return t0 + min(max(x / max(self.width(), 1), 0.0), 1.0) * (t1 - t0)

    HANDLE_PX = 6

    def _handle_at(self, x: float) -> int | None:
        """0 or 1 when *x* is within reach of the range's start or end line (the nearer one), else None."""
        t0, t1 = self.strip.limits
        px = self.width() / max(t1 - t0, 1e-9)
        near = sorted((abs((t - t0) * px - x), i) for i, t in enumerate(self.strip.range))
        return near[0][1] if near[0][0] <= self.HANDLE_PX else None

    def mousePressEvent(self, e) -> None:
        self._drag = self._handle_at(e.position().x())
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if not e.buttons() & Qt.LeftButton:
            self.setCursor(Qt.SizeHorCursor if self._handle_at(e.position().x()) is not None else Qt.ArrowCursor)
            return
        t = self._t(e.position().x())
        if self._drag is None:
            self.strip.set_playhead(t)
            self.strip.playhead_moved.emit(self.strip.playhead)
            return
        a, b = self.strip.range
        self.strip.set_range(*sorted((t, b) if self._drag == 0 else (a, t)))
        self.strip.handle_dragged.emit(t)
        self._drag = 0 if self.strip.range[0] == t else 1       # a handle dragged past the other becomes it

    def mouseReleaseEvent(self, _e) -> None:
        if self._drag is not None:
            self._drag = None
            self.strip.range_changed.emit(*self.strip.range)

    def paintEvent(self, _e) -> None:
        s, p = self.strip, QPainter(self)
        t0, t1 = s.limits
        p.fillRect(self.rect(), QColor("#1c1c1c"))
        px = self.width() / max(t1 - t0, 1e-9)
        p.setPen(QColor("#a0a0a0"))
        for t, level in ruler_ticks(t0, t1, px):
            if level == 0:
                x = (t - t0) * px
                p.drawLine(int(x), 0, int(x), 6)
                p.drawText(int(x) + 3, 13, f"{t:g}")
        top = s.RULER_H + (s.ROW_H if s.marks else 0)       # the marks take the row under the ruler
        font = p.font()
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        p.setFont(font)
        for name, a, b in s.marks:
            box = QRectF((a - t0) * px, s.RULER_H, max((b - a) * px, 1.0), s.ROW_H - 1)
            p.fillRect(box, QColor("#3a3a52"))
            p.setPen(QColor("#8888b0"))
            p.drawRect(box.adjusted(0, 0, -1, 0))
            p.setPen(QColor("#d8d8f0"))
            p.drawText(box.adjusted(3, 0, -2, 0), Qt.AlignVCenter | Qt.AlignLeft,
                       p.fontMetrics().elidedText(name, Qt.ElideRight, max(int(box.width()) - 5, 0)))
        for row in range(len(s.bands)):         # a faint track under every band, so a gap reads as a gap
            p.fillRect(QRectF(0, top + row * s.ROW_H, self.width(), s.ROW_H - 1), QColor("#262626"))
        for row, band in enumerate(s.bands):
            faint = QColor(band.colour)
            faint.setAlphaF(0.3)
            for rect, _b in band_rects([Band(band.name, band.others)], t0, t1, self.width(), s.ROW_H):
                p.fillRect(rect.translated(0, top + row * s.ROW_H).adjusted(0, 0, 0, -1), faint)
        for rect, band in band_rects(s.bands, t0, t1, self.width(), s.ROW_H):
            p.fillRect(rect.translated(0, top).adjusted(0, 0, 0, -1), QColor(band.colour))
        a, b = ((s.range[0] - t0) * px, (s.range[1] - t0) * px)
        shade = QColor(0, 0, 0, 140)             # outside the chosen range is dimmed, the range itself stays bright
        p.fillRect(QRectF(0, 0, max(a, 0), self.height()), shade)
        p.fillRect(QRectF(b, 0, max(self.width() - b, 0), self.height()), shade)
        for row, band in enumerate(s.bands):     # the band's name on it, on a dark chip, in the band's colour
            text = f"{band.name}  "
            w = p.fontMetrics().horizontalAdvance(text) + 8
            chip = QRectF(2, top + row * s.ROW_H, w, s.ROW_H - 1)
            p.fillRect(chip, QColor(0, 0, 0, 200))
            p.setPen(QColor(band.colour).lighter(150))
            p.drawText(chip.adjusted(4, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, band.name)
        p.setPen(QPen(QColor("#ffe040"), 2))
        p.drawLine(int(a), 0, int(a), self.height())
        p.drawLine(int(b), 0, int(b), self.height())
        p.setPen(QPen(QColor("#ff6060"), 1))
        x = (s.playhead - t0) * px
        p.drawLine(int(x), 0, int(x), self.height())


class ImageView(QWidget):
    """One camera's picture, aspect-fitted without margins: the wheel zooms at the cursor, a drag pans, a double
    click fits again; the zoom stays when the picture is replaced. The pointer carries the area query circle;
    moving over the picture emits ``hovered`` (picture pixels with the radius). A click gives the picture the
    keyboard focus, so arrow keys reach the window and not a field that was being edited. While *busy_text* is set
    the picture is dimmed and the text is drawn over it beside a spinner."""

    hovered = Signal(float, float, float)
    picked = Signal()
    view_changed = Signal()

    def __init__(self, name: str, thumbnail: bool = False) -> None:
        super().__init__()
        self.name, self.thumbnail = name, thumbnail
        self.image: QImage | None = None
        self.view: list[float] | None = None
        self.progress: float | None = None          # share 0..1 of this camera's work; None: no bar
        self.override = False                       # the camera's settings differ from All cameras
        self.dimmed = False                         # the picture is stale until its result arrives
        self.busy_text = ""                         # what is being waited for, drawn over the picture
        self._spin = 0
        self._spinner = QTimer(self)
        self._spinner.setInterval(90)
        self._spinner.timeout.connect(self._spun)
        self.setFocusPolicy(Qt.ClickFocus)
        self.overlay: Callable[[QPainter, Callable[[float, float], QPointF]], None] | None = None
        self.circle = True                          # the area query circle follows the pointer
        self._cursor: QPointF | None = None
        self._press: QPointF | None = None
        self._moved = False
        self.setMouseTracking(True)
        self.setMinimumSize(40, 30)

    # --- geometry
    def _extent(self) -> tuple:
        return (0.0, 0.0, float(self.image.width()), float(self.image.height()))

    def _fit(self) -> float:
        return fit_across(self.image.width(), self.image.height(), self.width(), self.height())

    def geometry_now(self) -> tuple[float, float, float]:
        """(centre x, centre y, widget pixels per picture pixel)."""
        if self.view is None:
            across = self._fit()
            return self.image.width() / 2, self.image.height() / 2, self.width() / across
        return self.view[0], self.view[1], self.width() / self.view[2]

    def scale(self) -> float:
        return self.geometry_now()[2] if self.image is not None else 1.0

    def to_widget(self, x: float, y: float) -> QPointF:
        cx, cy, k = self.geometry_now()
        return QPointF((x - cx) * k + self.width() / 2, (y - cy) * k + self.height() / 2)

    def to_image(self, pos: QPointF) -> tuple[float, float]:
        cx, cy, k = self.geometry_now()
        return cx + (pos.x() - self.width() / 2) / k, cy + (pos.y() - self.height() / 2) / k

    def query_radius(self) -> float:
        return area_radius_img(self.scale())

    def set_image(self, image: QImage | None, dimmed: bool = False) -> None:
        self.image, self.dimmed = image, dimmed
        self.update()

    def fit(self) -> None:
        self.view = None
        self.update()
        self.view_changed.emit()

    # --- events
    def wheelEvent(self, e) -> None:
        if self.image is None or self.thumbnail:
            return
        cx, cy, k = self.geometry_now()
        pos = e.position()
        self.view = wheel_view(self._extent(), (self.width(), self.height()), (cx, cy, self.width() / k), self._fit(),
                               (pos.x(), pos.y()), e.angleDelta().y(), self.view)
        self.update()
        self.view_changed.emit()

    def mouseDoubleClickEvent(self, _e) -> None:
        self.fit()

    def set_busy(self, text: str) -> None:
        """Show *text* with a spinner over the (dimmed) picture; an empty text removes both."""
        self.busy_text = text
        if text and not self._spinner.isActive():
            self._spinner.start()
        elif not text:
            self._spinner.stop()
        self.update()

    def _spun(self) -> None:
        self._spin = (self._spin + 30) % 360
        self.update()

    def mousePressEvent(self, e) -> None:
        self._press, self._moved = e.position(), False
        self.setFocus(Qt.MouseFocusReason)

    def mouseMoveEvent(self, e) -> None:
        self._cursor = e.position()
        if self.image is not None and self._press is not None and e.buttons() & Qt.LeftButton and not self.thumbnail:
            d = e.position() - self._press
            if self._moved or d.manhattanLength() >= 5:
                self._moved = True
                cx, cy, k = self.geometry_now()
                if self.view is not None:
                    self.view = slid_view(self._extent(), (self.width(), self.height()), cx - d.x() / k,
                                          cy - d.y() / k, self.view[2], self.view)
                    self._press = e.position()
                    self.view_changed.emit()
        elif self.image is not None and not self.thumbnail:
            self.hovered.emit(*self.to_image(e.position()), self.query_radius())
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        click = self._press is not None and not self._moved and e.button() == Qt.LeftButton
        self._press = None
        if not click:
            return
        if self.thumbnail:
            self.picked.emit()

    def leaveEvent(self, _e) -> None:
        self._cursor = None
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101010"))
        if self.image is None:
            self._paint_busy(p)
            return
        cx, cy, k = self.geometry_now()
        w, h = self.image.width() * k, self.image.height() * k
        p.drawImage(QRectF(self.width() / 2 - cx * k, self.height() / 2 - cy * k, w, h), self.image)
        if self.overlay is not None:
            self.overlay(p, self.to_widget)
        if self.dimmed:
            p.fillRect(self.rect(), QColor(0, 0, 0, 120))
        self._paint_busy(p)
        p.setPen(QColor("#c0c0c0"))
        p.drawText(6, 14, self.name + (" *" if self.override else ""))
        if self.progress is not None:
            p.fillRect(QRectF(0, self.height() - 3, self.width() * self.progress, 3), QColor("#40c060"))
        if self._cursor is not None and not self.thumbnail and self.circle:
            r = QUERY_DRAW_RADIUS
            p.setPen(QPen(QColor("#ffffff"), 1))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self._cursor, r, r)


    def _paint_busy(self, p: QPainter) -> None:
        if not self.busy_text:
            return
        font = p.font()
        font.setPointSize(font.pointSize() + (0 if self.thumbnail else 3))
        p.setFont(font)
        metrics = p.fontMetrics()
        size = 14 if self.thumbnail else 26
        width = size + 8 + metrics.horizontalAdvance(self.busy_text)
        x, y = (self.width() - width) / 2, self.height() / 2
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(QRectF(x - 8, y - size / 2 - 6, width + 16, size + 12), QColor(0, 0, 0, 170))
        p.setPen(QPen(QColor("#ffffff"), 3))
        p.drawArc(QRectF(x, y - size / 2, size, size), -self._spin * 16, 270 * 16)
        p.setPen(QColor("#ffffff"))
        p.drawText(QPointF(x + size + 8, y + metrics.ascent() / 2 - 1), self.busy_text)


QUERY_DRAW_RADIUS = 12.0


class CameraStage(QWidget):
    """The cameras of a tool in one of three layouts (:data:`LAYOUTS`) without scrolling. Cells are placed by
    :func:`stage_cells`; each picture is aspect-fitted into its cell."""

    focus_changed = Signal(str)
    query = Signal(str, float, float, float)         # camera, x, y (picture pixels), radius (picture pixels)

    def __init__(self) -> None:
        super().__init__()
        self.views: dict[str, ImageView] = {}
        self.mode, self.focus = LAYOUTS[1], ""
        self.circle = True                          # the views show the area query circle
        self.setMinimumSize(320, 240)

    def set_cameras(self, names: list[str]) -> None:
        for v in self.views.values():
            v.deleteLater()
        self.views = {}
        for n in names:
            v = ImageView(n)
            v.circle = self.circle
            v.setParent(self)
            v.hovered.connect(lambda x, y, r, n=n: self.query.emit(n, x, y, r))
            v.picked.connect(lambda n=n: self.set_focus(n))
            self.views[n] = v
        self.focus = names[0] if names else ""
        self.relayout()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.relayout()

    def set_focus(self, name: str) -> None:
        if name in self.views and name != self.focus:
            self.focus = name
            self.relayout()
            self.focus_changed.emit(name)

    def set_image(self, name: str, image: QImage | None, dimmed: bool = False) -> None:
        self.views[name].set_image(image, dimmed)

    def _aspect(self) -> float:
        for v in self.views.values():
            if v.image is not None:
                return v.image.width() / v.image.height()
        return 16 / 9

    def resizeEvent(self, _e) -> None:
        self.relayout()

    def relayout(self) -> None:
        names = list(self.views)
        if not names:
            return
        focus = names.index(self.focus) if self.focus in names else 0
        cells = stage_cells(self.mode, len(names), focus, self.width(), self.height(), self._aspect())
        large = {names[focus]} if self.mode != "grid" else set()
        for n, cell in zip(names, cells):
            v = self.views[n]
            v.setVisible(not cell.isEmpty())
            v.thumbnail = self.mode == "one + thumbnails" and n not in large
            if not cell.isEmpty():
                v.setGeometry(cell.toRect())


class ToolWindow(QWidget):
    """The shell. Fill :attr:`settings` (a form), call :meth:`set_cameras`, feed pictures to :attr:`stage`, bands
    to :attr:`time`, classes to :attr:`legend`, text to :meth:`say`, and connect :attr:`run_requested`."""

    run_requested = Signal()
    query = Signal(str, float, float, float)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(title)
        self.settings = QFormLayout()
        self.settings.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.settings.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.settings.setRowWrapPolicy(QFormLayout.DontWrapRows)
        self.settings.setHorizontalSpacing(10)
        self.settings.setVerticalSpacing(6)
        self.settings.setContentsMargins(0, 0, 8, 0)
        side = QWidget()
        side.setLayout(self.settings)
        side.setFixedWidth(SIDE_WIDTH)
        self.side = side
        self.layout_buttons = {m: QPushButton(m) for m in LAYOUTS}
        self.camera_label = QLabel()
        top = self.top_row = QHBoxLayout()
        for m, b in self.layout_buttons.items():
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, m=m: self.set_layout(m))
            top.addWidget(b)
        top.addStretch(1)
        top.addWidget(self.camera_label)
        self.legend = LegendStrip()
        self.stage = CameraStage()
        self.why = QLabel()
        self.time = TimeStrip()
        self.status = ElidedLabel()
        self.status.setMinimumHeight(24)
        self.status.setStyleSheet("padding: 2px 6px; background: #f4f4f4; border: 1px solid #d8d8d8; border-radius: 3px;")
        self.progress = ProgressLine()
        self.run_button, self.close_button = QPushButton("Run"), QPushButton("Close")
        self.run_button.clicked.connect(self.run_requested)
        self.close_button.clicked.connect(self.close)
        self.stage.setFocusPolicy(Qt.ClickFocus)
        self.stage.query.connect(self.query)
        self.stage.focus_changed.connect(self._focus_changed)
        self.fps: dict[str, float] = {}          # frames per second of each camera, for the arrow keys
        self.time.handle_dragged.connect(self._show_frame_at)
        centre = self.centre = QVBoxLayout()
        for item in (top, self.legend, self.stage, self.why, self.time):
            centre.addLayout(item) if hasattr(item, "addWidget") else centre.addWidget(item)
        centre.setStretchFactor(self.stage, 1)
        body = QHBoxLayout()
        body.addWidget(side)
        body.addLayout(centre, 1)
        self.run_bar = QWidget()
        bar = QHBoxLayout(self.run_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(self.status, 1)
        bar.addWidget(self.progress)
        bar.addWidget(self.run_button)
        bar.addWidget(self.close_button)
        root = QVBoxLayout(self)
        root.addLayout(body, 1)
        root.addWidget(self.run_bar)
        self.set_layout(LAYOUTS[1])
        self.resize(1200, 760)

    def add_group(self, title: str) -> None:
        """A heading row in the settings column: a bold title over a thin rule, with room above (not the first)."""
        head = QLabel(title)
        head.setStyleSheet("font-weight: bold; color: #404040; border-bottom: 1px solid #c8c8c8; padding-bottom: 1px;")
        if self.settings.rowCount():
            head.setContentsMargins(0, 8, 0, 0)
        self.settings.addRow(head)

    def _leave_fields(self) -> None:
        """Watch the fields: Enter and Escape in one, and a click on the time strip, give the keyboard back to the
        pictures, where the arrow keys step frames."""
        for kind in (QAbstractSpinBox, QLineEdit, QComboBox):
            for field in self.findChildren(kind):
                field.installEventFilter(self)
        self.time.canvas.installEventFilter(self)

    def eventFilter(self, obj, e) -> bool:
        if e.type() == QEvent.KeyPress and e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            QTimer.singleShot(0, self.stage.setFocus)      # after the field has taken the value
        elif e.type() == QEvent.MouseButtonPress and obj is self.time.canvas:
            self.stage.setFocus()
        return False

    def set_layout(self, mode: str) -> None:
        for m, b in self.layout_buttons.items():
            b.setChecked(m == mode)
        self.stage.set_mode(mode)

    def set_cameras(self, names: list[str]) -> None:
        self.stage.set_cameras(names)
        self._focus_changed(self.stage.focus)

    def _focus_changed(self, name: str) -> None:
        self.camera_label.setText(name)

    def _show_frame_at(self, t: float) -> None:
        """The playhead goes to *t* (a dragged range line shows its frame)."""
        self.time.set_playhead(t)
        self.time.playhead_moved.emit(t)

    def keyPressEvent(self, e) -> None:
        """Left and right step the playhead by a frame of the large camera."""
        if e.key() in (Qt.Key_Left, Qt.Key_Right) and self.stage.focus:
            step = (1 if e.key() == Qt.Key_Right else -1) / self.fps.get(self.stage.focus, 30.0)
            lo, hi = self.time.limits
            self._show_frame_at(min(max(self.time.playhead + step, lo), hi))
            return
        super().keyPressEvent(e)

    def set_status(self, text: str, error: bool = False) -> None:
        """The status line: red when *error* (what blocks Run and what to do about it)."""
        self.status.error = error
        self.status.setText(text)
        self.status.update()

    def say(self, why: str = "", status: str | None = None) -> None:
        """The one-line answer under the pictures and, when given, the status line."""
        self.why.setText(why)
        if status is not None:
            self.set_status(status)

    def open_with(self, t0: float, t1: float, playhead: float, camera: str | None = None,
                  limits: tuple[float, float] | None = None) -> None:
        """Show the window on a range, a playhead and a camera (the dot view's, when opened from it)."""
        self._leave_fields()
        self.time.set_limits(*(limits or (t0, t1)))
        self.time.set_range(t0, t1)
        self.time.set_playhead(playhead)
        if camera:
            self.stage.set_focus(camera)
        self.show()
