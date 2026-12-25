# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What is shown along the time bar of the capture view: how each camera is timed, and the bookmarks."""
from __future__ import annotations

from collections import Counter

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QStyle, QToolTip, QVBoxLayout, QWidget

from app.fine_timing import FineTimingJob
from posetrak.db.bookmark_time import bookmark_times
from posetrak.db.capture_plans import get_plan
from posetrak.db.manual_sync import left_out_cameras
from posetrak.db.trial_sync import capture_camera_labels
from posetrak.sync.qualification_text import MANUAL_WORD, aside_words

_LANE_PX = 6  # height of one camera's line
_MARK_PX = 6  # half the width of a bookmark's mark, and how near to it the pointer has to be
FINE, WHOLE, QUICK, NO_TIMING, NO_VIDEO = "fine", "whole video", "quick", "no timing", "no video"
_BEAD_PX = 4  # a manual sync is drawn as beads of this width, as far apart
# Told apart also without red and green, by lightness and by height: a quick timing is half as high as the
# others, a manual sync is a row of beads, and no timing is a dashed line. All stand out from a light and from a dark window.
_COLOURS = {FINE: QColor("#12804a"), WHOLE: QColor("#4a98dc"), QUICK: QColor("#cf8a00"), NO_TIMING: QColor("#8a8a8a"),
            MANUAL_WORD: QColor("#b432f2")}


class _AlongBar(QWidget):
    """A widget as long as the time bar *slider* above it, drawn again whenever that is."""

    slider = None  # in milliseconds

    def follow(self, slider) -> None:
        """Follow the time bar of a view."""
        self.slider = slider
        slider.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.slider and event.type() == QEvent.Type.Paint:
            self.update()  # the bar gets its range when its view has loaded
        return False

    def _x(self, time_s: float) -> float:
        """Where the time bar's handle is at a time."""
        slider = self.slider
        handle = slider.style().pixelMetric(QStyle.PixelMetric.PM_SliderLength, None, slider)
        low, high = slider.minimum() / 1000, slider.maximum() / 1000
        left = self.mapFromGlobal(slider.mapToGlobal(QPoint(0, 0))).x() + handle / 2
        share = (min(max(time_s, low), high) - low) / max(high - low, 1e-9)
        return left + share * (slider.width() - handle)

    def time_at(self, x: float) -> float:
        """The time at a place on the band, in seconds."""
        low, high = self.slider.minimum() / 1000, self.slider.maximum() / 1000
        start, end = self._x(low), self._x(high)
        return low + (high - low) * min(max((x - start) / max(end - start, 1e-9), 0.0), 1.0)


class _Lanes(_AlongBar):
    """One line per camera, as long as the time bar above it, in the colour of its timing. Nothing is drawn where
    a camera has no video."""

    def __init__(self, band: TimingBand) -> None:
        super().__init__(band)
        self._band = band
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.DefaultContextMenu)
        self.setMouseTracking(True)

    def paintEvent(self, _event) -> None:
        slider = self.slider
        if slider is None or slider.maximum() <= slider.minimum():
            return
        painter = QPainter(self)
        left, right = int(self._x(slider.minimum() / 1000)), int(self._x(slider.maximum() / 1000))
        for lane, videos in enumerate(self._band.cameras.values()):
            top, height = lane * _LANE_PX, _LANE_PX - 1
            if any(v is None for v in videos):
                painter.setPen(QPen(_COLOURS[NO_TIMING], 1, Qt.PenStyle.DashLine))
                painter.drawLine(left, top + height // 2, right, top + height // 2)
            for video in filter(None, videos):
                if video.manual:
                    x, end = self._x(video.span[0]), self._x(video.span[1])
                    while x < end:
                        painter.fillRect(QRectF(x, top, min(_BEAD_PX, end - x), height), _COLOURS[MANUAL_WORD])
                        x += 2 * _BEAD_PX
                    continue
                for (a, b), kind in ((video.span, WHOLE if video.whole else QUICK), *((f, FINE) for f in video.fine)):
                    x, gap = self._x(a), height // 2 if kind == QUICK else 0
                    painter.fillRect(QRectF(x, top + gap, max(self._x(b) - x, 1), height - gap), _COLOURS[kind])

    def _tell(self, x: float, place: QPoint) -> None:
        QToolTip.showText(place, self._band.words_at(self.time_at(x)), self)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            self._tell(event.pos().x(), event.globalPos())
            return True
        return super().event(event)

    def mouseMoveEvent(self, event) -> None:
        if QToolTip.isVisible():  # it follows the pointer
            self._tell(event.position().x(), event.globalPosition().toPoint())

    def contextMenuEvent(self, event) -> None:
        self._band.menu(self.time_at(event.pos().x())).exec(event.globalPos())


class TimingBand(QWidget):
    """How a capture's cameras are timed along the time bar, and at the time shown, and "Fine timing for this
    range". Hidden for a timing that cannot be made fine in ranges."""

    timed = Signal()  # a range was timed finely: the view can take the finer timing

    def __init__(self, conn, session_path, capture_id: str, marked, job: FineTimingJob | None = None) -> None:
        """
        Args:
            conn: The session.
            session_path: Its file, for the connection of the worker.
            capture_id: ``captures.id``.
            marked: Called for the range marked in the view, ``(start, end)`` in seconds, or None.
            job: The window's fine timing, which goes on when this page is closed; None makes one that ends
                with the page.
        """
        super().__init__()
        self._conn, self._session_path, self._capture_id, self._marked = conn, session_path, capture_id, marked
        self.slider = None
        self.cameras: dict[str, list] = {}  # label -> the ``VideoTiming`` of each video, None for one without timing
        self._config_id: str | None = None
        self._message, self._message_at = "", 0  # how the reading ended, shown until the playhead leaves this place
        self._own_job = job is None
        self.job = job or FineTimingJob()
        self.job.changed.connect(self._on_job_changed)
        self.job.ended.connect(self._on_job_ended)
        self.lanes, self.status, self.stop_button = _Lanes(self), QLabel(), QPushButton("Stop")
        self.stop_button.clicked.connect(self.job.stop)
        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 6, 0)
        row.addWidget(self.status, 1)
        row.addWidget(self.stop_button)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        root.addWidget(self.lanes)
        root.addLayout(row)
        self.hide()

    def show_view(self, slider, config_id: str | None) -> None:
        """Follow the time bar of a view.

        Args:
            slider: The view's time bar, in milliseconds.
            config_id: The timing the view shows; None hides the band.
        """
        self.slider, self._config_id = slider, config_id
        self.lanes.follow(slider)
        slider.installEventFilter(self)
        self.refresh()

    def eventFilter(self, watched, event) -> bool:
        # The view moves its time bar without a signal; it is painted for every move.
        if watched is self.slider and event.type() == QEvent.Type.Paint:
            if self.slider.value() != self._message_at:
                self._message = ""
            self._show_line()
        return False

    def refresh(self) -> None:
        """Read again how the cameras are timed."""
        from posetrak.analysis.fine_timing import video_timings

        try:
            timings = video_timings(self._conn, self._capture_id, self._config_id) if self._config_id else None
        except (ValueError, OSError, ImportError):  # not such a timing, or its files or the decoder are not here
            timings = None
        self.cameras = {}
        if timings is not None:
            found = {t.video_id: t for t in timings if t.span}
            left_out = left_out_cameras(self._conn, self._capture_id).values()
            for video, label in capture_camera_labels(self._conn, self._capture_id).items():
                if video in found or label not in left_out:
                    self.cameras.setdefault(label, []).append(found.get(video))
        self.lanes.setFixedHeight(max(1, len(self.cameras) * _LANE_PX))
        self.setVisible(timings is not None)
        self.lanes.update()
        self._show_line()

    def states_at(self, time_s: float) -> dict[str, str]:
        """Camera label -> how it is timed at a moment."""
        def state(videos):
            there = [v for v in videos if v and v.span[0] <= time_s <= v.span[1]]
            if not there:
                return NO_TIMING if None in videos else NO_VIDEO
            if there[0].manual:
                return MANUAL_WORD
            return FINE if any(a <= time_s <= b for v in there for a, b in v.fine) else WHOLE if there[0].whole else QUICK

        return {label: state(videos) for label, videos in self.cameras.items()}

    def words_at(self, time_s: float) -> str:
        """The state of every camera at a moment, a line for each."""
        return "\n".join(f"{label} - {state}" for label, state in self.states_at(time_s).items())

    def _show_line(self) -> None:
        """Show the progress of the reading, else how the moment shown is timed."""
        reading = self.job.busy and self.job.capture_id == self._capture_id
        text = self.job.text if reading else self._message
        if not text and self.slider is not None:
            states = Counter(self.states_at(self.slider.value() / 1000).values())
            best = next((s for s in (FINE, WHOLE, QUICK) if states[s]), None)
            there = states.total() - states[NO_VIDEO]
            text = (f"{best.capitalize()}: {states[best]} of {there} cameras" if best else "No timing here") + aside_words(
                states[MANUAL_WORD], ())
        self.status.setText(text)
        self.stop_button.setVisible(reading)
        self.stop_button.setEnabled(reading and text != "Stopping…")

    def _trial_at(self, time_s: float):
        """(start, end) of the shortest trial at a time, or None."""
        return self._conn.execute(
            "SELECT time_start_s, time_end_s FROM trials WHERE capture_id = ? AND"
            " time_start_s <= ? AND time_end_s >= ? ORDER BY time_end_s - time_start_s LIMIT 1",
            (self._capture_id, time_s, time_s)).fetchone()

    def menu(self, time_s: float) -> QMenu:
        """The menu at a time: fine timing for the marked range, else for the trial there."""
        menu = QMenu(self)
        wanted = self._marked() or self._trial_at(time_s)
        action = menu.addAction(f"Fine timing for this range ({wanted[0]:.1f}–{wanted[1]:.1f} s)" if wanted else
                                "Fine timing for this range (mark a range, or point at a trial)")
        action.setEnabled(wanted is not None and not self.job.busy)
        action.triggered.connect(lambda: self.time_range(*wanted))
        return menu

    def time_range(self, start_s: float, end_s: float) -> None:
        """Time a range finely in the background."""
        self.job.start(self._session_path, self._capture_id, start_s, end_s, self._config_id,
                       f"{start_s:.1f}–{end_s:.1f} s")

    def _on_job_changed(self, text: str) -> None:
        if self.job.capture_id != self._capture_id:
            return
        if not self.job.busy and self.slider is not None:
            # That every camera is fine is what the line says by itself; anything else must be read by the user.
            done = text.startswith("Timing: fine ·") and "," not in text
            self._message, self._message_at = "" if done else text, self.slider.value()
        self._show_line()

    def _on_job_ended(self, whole: bool) -> None:
        if self.job.capture_id == self._capture_id:
            self.refresh()
            if whole:
                self.timed.emit()

    def shutdown(self) -> None:
        """Leave the fine timing; one that belongs to this page is stopped, and what was read is kept."""
        if self._own_job:
            self.job.shutdown()
        else:
            self.job.changed.disconnect(self._on_job_changed)
            self.job.ended.disconnect(self._on_job_ended)


class BookmarkRow(_AlongBar):
    """The bookmarks of a capture as marks along the time bar. Hidden when there is none to show."""

    chosen = Signal(float)  # the time of the bookmark that was clicked, in seconds

    def __init__(self) -> None:
        super().__init__()
        self.marks: list[tuple[float, str]] = []  # (time, words)
        self.setFixedHeight(_MARK_PX * 2)
        self.setMouseTracking(True)
        self.hide()

    def show_view(self, conn, capture_id: str, config_id: str | None, slider) -> None:
        """Show the bookmarks of a capture; one without a time on the timing is not shown.

        Args:
            conn: The session.
            capture_id: ``captures.id``.
            config_id: The timing the view shows; None shows no bookmarks.
            slider: The view's time bar, in milliseconds.
        """
        self.follow(slider)
        self.marks = []
        for item in bookmark_times(conn, capture_id, config_id=config_id).bookmarks if config_id else ():
            if item.shared_time_s is not None:
                mark = item.bookmark
                plan = get_plan(conn, mark["plan_id"]) if mark["plan_id"] else None
                topic = [t["label"] for t in plan["topics"] if t["id"] == mark["topic_id"]] if plan else []
                name = " · ".join([*topic, *filter(None, [mark["note"]])]) or "Bookmark"
                self.marks.append(
                    (item.shared_time_s, f"{name}\n{item.shared_time_s:.2f} s ± {item.shared_uncertainty_s:.2f} s"))
        self.setVisible(bool(self.marks))
        self.update()

    def _drawn(self) -> list[tuple[float, str]]:
        """The bookmarks within the time bar."""
        return [m for m in self.marks if self.slider.minimum() <= m[0] * 1000 <= self.slider.maximum()]

    def marks_at(self, x: float) -> list[tuple[float, str]]:
        """The bookmarks under the pointer, the nearest first."""
        return sorted((m for m in self._drawn() if abs(self._x(m[0]) - x) <= _MARK_PX), key=lambda m: abs(self._x(m[0]) - x))

    def paintEvent(self, _event) -> None:
        painter, colour, r = QPainter(self), self.palette().windowText().color(), _MARK_PX - 1
        painter.setPen(colour)
        painter.setBrush(colour)
        for time_s, _ in self._drawn():
            x = self._x(time_s)
            painter.drawPolygon(QPolygonF([QPointF(x - r, 1), QPointF(x + r, 1), QPointF(x, self.height() - 2)]))

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            QToolTip.showText(event.globalPos(), "\n".join(words for _, words in self.marks_at(event.pos().x())), self)
            return True
        return super().event(event)

    def mouseMoveEvent(self, event) -> None:
        on_mark = self.marks_at(event.position().x())
        self.setCursor(Qt.CursorShape.PointingHandCursor if on_mark else Qt.CursorShape.ArrowCursor)
        if not on_mark:
            QToolTip.hideText()

    def mousePressEvent(self, event) -> None:
        found = self.marks_at(event.position().x())
        if found and event.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit(found[0][0])
